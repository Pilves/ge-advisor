"""Wallet interventions shared by the two archived engines. Standard library only."""

from collections import Counter
from datetime import UTC, date, datetime, time
from functools import lru_cache
from zoneinfo import ZoneInfo

DAY = 86400
LONDON = ZoneInfo("Europe/London")
RAID = date(2026, 10, 20)
CONTENT = frozenset(
    date.fromisoformat("2026-" + d)
    for d in ("10-20", "10-28", "11-03", "11-11", "11-18", "11-25", "12-01", "12-09")
)
ARCHIVE = ("unchanged", "dated", "always", "dated_pause", "calendar", "wednesday")
MAIN = (*ARCHIVE, "eighth", "short", "young", "dated_young", "market")
WEEK = ("unchanged", "dated", "dated_pause", "tuesday", "market")


@lru_cache(maxsize=30000)
def overlaps(ts, when):
    """Two hours cannot reach any next day's 11 am window. Boundaries are half-open."""
    local = datetime.fromtimestamp(ts, LONDON).date()
    if local != when:
        return False
    start = int(datetime.combine(local, time(11), LONDON).timestamp())
    return ts < start + 4 * 3600 and ts + 2 * 3600 > start


class Rule:
    def __init__(self, mode, *, launch=RAID, first=None, alerts=None):
        if mode not in MAIN + WEEK:
            raise ValueError(f"Unknown intervention {mode}")
        if mode in ("young", "dated_young") and first is None:
            raise ValueError("Missing trading history")
        if mode == "market" and alerts is None:
            raise ValueError("Missing broad decline signals")
        self.mode, self.launch = mode, launch
        self.first, self.alerts = first, alerts
        self.start = int(datetime.combine(launch, time(), UTC).timestamp()) - DAY
        self.stop = self.start + (4 if mode == "short" else 7) * DAY
        self.counts = Counter()

    def limit(self, ts, capital):
        if self.mode == "always" or (self.mode == "market" and ts in self.alerts):
            return capital // 10
        if self.start <= ts < self.stop:
            if self.mode == "eighth":
                return capital // 8
            if self.mode in ("dated", "dated_pause", "short", "dated_young"):
                return capital // 10
        return None

    def pause(self, ts):
        if self.mode in ("dated_pause", "tuesday"):
            return overlaps(ts, self.launch)
        if self.mode in ("wednesday", "calendar"):
            day = datetime.fromtimestamp(ts, LONDON).date()
            match = day in CONTENT if self.mode == "calendar" else day.weekday() == 2
            return match and overlaps(ts, day)
        return False

    def apply(self, ts, offers, capital):
        self.counts["proposed"] += len(offers)
        if self.pause(ts):
            self.counts["paused"] += len(offers)
            return []
        limit = self.limit(ts, capital)
        result = []
        for order in offers:
            if self.mode in ("young", "dated_young"):
                first = self.first.get(order["item_id"])
                if first is not None and 0 < ts - first < 21 * DAY:
                    self.counts["young"] += 1
                    continue
            if limit is not None:
                qty = min(order["qty"], limit // order["bid"])
                if qty <= 0:
                    self.counts["unaffordable"] += 1
                    continue
                if qty < order["qty"]:
                    self.counts["reduced"] += 1
                    order = {**order, "qty": qty}
                self.counts["protected"] += 1
            result.append(order)
        self.counts["placed"] += len(result)
        return result


def guarded(parent):
    """Keep admission and reprice limits in force without modifying either simulator."""

    class Guarded(parent):
        def place(self, d, offers, exempt, history):
            revised = self.rule.apply(d, offers, self.capital)
            if self.decisions and self.decisions[-1]["ts"] == d:
                self.decisions[-1]["accepted"] = [o["item_id"] for o in revised]
            super().place(d, revised, exempt, history)

        def _manage_buy(self, slot, t, d, *args, **kwargs):
            # Use placement time so a rule that expires today still protects yesterday's bid.
            limit = self.rule.limit(t.ts, self.capital)
            if limit is None:
                return super()._manage_buy(slot, t, d, *args, **kwargs)
            remaining = limit - t.spent - t.unspent
            if remaining < 0:
                raise ValueError("Overcommitted an exposure at admission or settlement")
            # The pinned managers use cash + unspent to size a reprice. Restrict additional
            # funding only. A cancellation or a lower bid must still release its entire refund.
            withheld = max(0, self.cash - remaining)
            self.cash -= withheld
            try:
                super()._manage_buy(slot, t, d, *args, **kwargs)
            finally:
                self.cash += withheld
            if t.spent + t.unspent > limit:
                raise ValueError("Overcommitted an exposure when managing an order")

    return Guarded


def audit(account):
    """Check all ticket histories, including cancelled orders and partial buys."""
    counts = account.rule.counts
    orders = [*account.closed, *account.open.values()]
    omitted = sum(counts[why] for why in ("paused", "unaffordable", "young"))
    if len(orders) != counts["placed"] or len(orders) + omitted != counts["proposed"]:
        raise ValueError("Rejected and accepted orders do not reconcile")
    protected = peak = 0
    for order in orders:
        limit = account.rule.limit(order.ts, account.capital)
        if limit is not None:
            protected += 1
            funded = max(order.qty * order.bid, order.spent + order.unspent)
            if funded > limit:
                raise ValueError("Exceeded the per-ticket budget")
            peak = max(peak, funded)
    if protected != counts["protected"]:
        raise ValueError("Wrong number of protected orders")
    return {**counts, "max_protected_gp": peak}
