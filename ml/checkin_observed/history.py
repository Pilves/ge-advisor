"""Anonymous bounds for standing orders at the player's originally quoted price."""

from dataclasses import dataclass
from functools import lru_cache

from ge_advisor import reference_data
from ml.checkin_exit.execution import SETTINGS, supply
from ml.owner_quantity_labels import bounded_offers
from ml.roundtrip.market import HOUR, STEP, midnight

START = midnight("2026-11-18") * 1000
SPLIT = midnight("2026-12-02") * 1000
END = (midnight("2026-12-12") - 12 * HOUR) * 1000
MS = STEP * 1000
HOURS = (1, 4, 12)
RATES = tuple(sorted(SETTINGS, key=lambda a: (a.better, a.equal)))
RELIABLE = {"resolved", "execution_time_unknown"}


@dataclass(frozen=True)
class Evidence:
    requested: int
    lower: int
    upper: int
    cancelled: bool

    def __post_init__(self):
        if self.requested < 1 or not 0 <= self.lower <= self.upper <= self.requested:
            raise ValueError("Invalid unit counters")

    def interval(self, standing):
        return self.lower, self.requested if standing and self.cancelled else self.upper


@dataclass(frozen=True)
class Flow:
    expected: int
    valid: int
    events: tuple

    def estimate(self, rate, size, limit):
        if not limit:
            value = sum(q * (rate.equal if exact else rate.better) for _, q, exact in self.events)
            return min(size, value // 1000)
        return min(size, supply(self.events, limit, rate))

    @property
    def changes(self):
        return any(same for _, _, same in self.events)


@dataclass(frozen=True)
class Record:
    hours: int
    item: int
    offer: int
    limit: int
    earlier: bool
    terms: Evidence
    full: Flow
    edges: Flow

    @property
    def exact_sensitive(self):
        choices = [
            self.full.estimate(x, self.terms.requested, self.limit)
            for x in RATES
            if x.better == 100
        ]
        return min(choices) != max(choices)


def bounds(placed, hours, edges):
    """The main convention always skips the placement bucket, even on the minute."""
    if hours not in HOURS or placed < 0:
        raise ValueError("Check time")
    end = placed + 1000 * hours * HOUR
    if edges:
        return placed // MS, (end + MS - 1) // MS
    return placed // MS + 1, end // MS


def signals(market, at, hours, item, price, buy, expanded):
    start, stop = bounds(at, hours, expanded)
    g = market.five
    if not g.start <= start * STEP < stop * STEP <= market.stop:
        raise ValueError("Outside archive")
    events = []
    observed = 0
    for bar in range(start, stop):
        offset = bar - g.start // STEP
        if not 0 < int(g.seen[offset]) < (bar + 1) * STEP + 30:
            continue
        observed += 1
        row = g.bars[offset, market.index[item]]
        level = float(row["low"] if buy else row["high"])
        qty = int(row["lv"] if buy else row["hv"])
        at_price = 0 < level <= price if buy else level >= price
        if qty and at_price:
            events.append((bar - start, qty, level == price))
    return Flow(stop - start, observed, tuple(events))


class Observations:
    def __init__(self, conn, market):
        self.conn = conn
        self.market = market
        self.groups = {
            i: group.item_ids
            for group in reference_data.load_buy_limit_groups()
            for i in group.item_ids
        }
        self.limits = lru_cache(maxsize=32)(self.limits)
        self.fills = {}
        for item, oid, low, high in conn.execute(
            "SELECT item_id,offer_id,coalesce(low_ts,ts),ts FROM event_fills "
            "WHERE side='buy' AND qty>0"
        ):
            self.fills.setdefault(item, []).append((oid, low * 1000, high * 1000 + 999))
        self.unknown = {
            row[0] for row in conn.execute("SELECT offer_id FROM event_offers WHERE unobserved")
        }
        self.reasons = {}

    def limits(self, stamp):
        return {r[0]: r[3] for r in self.market.catalogues[stamp] if r[3] and r[3] > 0}

    def overlap(self, family, oid, first):
        begin = first - 4 * HOUR * 1000
        stop = first + 12 * HOUR * 1000
        return any(
            key != oid and hi >= begin and lo <= stop
            for i in family
            for key, lo, hi in self.fills.get(i, ())
        )

    def rows(self, side):
        buy = side == "buy"
        all_hours = {
            h: dict(bounded_offers(self.conn, side=side, horizon_seconds=h * HOUR)) for h in HOURS
        }
        if any(set(data) != set(all_hours[12]) for data in all_hours.values()):
            raise ValueError("Placement keys changed")
        passed = []
        for oid, row in all_hours[12].items():
            first = row["placed_ms"]
            item = row["item_id"]
            if not START <= first < END or item in (13190, 13192):
                continue
            tier = "cheap" if row["price"] < 50 else "other"
            cases = [v[oid] for v in all_hours.values()]
            reason = None
            if row["price"] < 1 or row["total"] < 1:
                reason = "invalid"
            elif not all(a["horizon_elapsed"] for a in cases):
                reason = "incomplete"
            elif oid in self.unknown or not all(a["reason"] in RELIABLE for a in cases):
                reason = "timing_or_counter"
            elif item not in self.market.index:
                reason = "market"
            group = self.groups.get(item, (item,))
            stamp = max((u for u in self.market.catalogues if u * 1000 < first), default=None)
            limits = self.limits(stamp) if stamp else {}
            if not reason and item not in limits:
                reason = "catalogue"
            if buy and not reason:
                if any(limits.get(k) != limits[item] for k in group):
                    reason = "unknown_family"
                elif self.overlap(group, oid, first):
                    reason = "family_activity"
            if reason:
                self.count(side, tier, reason)
                continue
            self.count(side, tier, "eligible")
            limit = limits[item] if buy else 0
            active = []
            for h, candidate in zip(HOURS, cases, strict=True):
                if any(row[k] != candidate[k] for k in ("item_id", "price", "total", "placed_ms")):
                    raise ValueError("Placement changed")
                evidence = Evidence(
                    row["total"],
                    candidate["lower"],
                    candidate["upper"],
                    candidate["cancelled_in_time"],
                )
                args = (self.market, first, h, item, row["price"], buy)
                active.append(
                    Record(
                        h,
                        item,
                        row["price"],
                        limit,
                        first < SPLIT,
                        evidence,
                        signals(*args, False),
                        signals(*args, True),
                    )
                )
            for a, b in zip(active, active[1:], strict=False):
                if a.terms.lower > b.terms.lower or a.terms.upper > b.terms.upper:
                    raise ValueError("Counters reversed")
            passed.extend(active)
        return passed

    def count(self, side, tier, reason):
        reasons = self.reasons.setdefault(side, {}).setdefault(tier, {})
        reasons[reason] = reasons.get(reason, 0) + 1
