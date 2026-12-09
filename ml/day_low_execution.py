"""Outcome tape for one fixed thirty-minute buy, four-hour hold and thirty-minute sale policy."""

import math
from collections import defaultdict
from functools import lru_cache
from numbers import Integral, Real

from ge_advisor import quality, reference_data
from ge_advisor.config import Config
from ge_advisor.engine.shadow import BUCKET_5M, FIVE_KNOWN_S, HOUR
from ge_advisor.engine.tax import net_proceeds

CAPITAL = 2_500_000
BARS = 6
WINDOW = BARS * BUCKET_5M
HOLD = 4 * HOUR


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def terms(reference_low, buy_limit):
    """Returns the integer bid and whole ticket size; a missing limit cannot fund an order."""
    if (
        not isinstance(reference_low, Real)
        or isinstance(reference_low, bool)
        or not math.isfinite(reference_low)
        or reference_low < 1
    ):
        return None, None
    bid = math.floor(reference_low)
    if not _integer(buy_limit) or buy_limit < 0:
        return bid, None
    return bid, min(int(buy_limit), CAPITAL // bid)


class SwingTape:
    """Read only a checkpoint's positive low-side trade prints and dated 5m response metadata."""

    def __init__(self, conn, as_of):
        if not _integer(as_of) or as_of <= 0:
            raise ValueError("Expected a positive Unix-second settlement cutoff")
        self.conn = conn
        self.as_of = int(as_of)
        self.exempt = reference_data.load_tax_exempt()
        self.cfg = Config()
        self.receipts = conn.execute(
            "SELECT ts,n_items,fetched_at FROM fetch_log WHERE endpoint='5m' "
            "AND ts>=? AND ts % ?=0 AND ts+?<? AND fetched_at>=ts+? AND fetched_at<? "
            "AND http_status=200 AND revised=0 AND n_items>0 ORDER BY ts",
            (self.cfg.model_epoch, BUCKET_5M, FIVE_KNOWN_S, self.as_of, BUCKET_5M, self.as_of),
        ).fetchall()
        # Training iterates many items per hour. Keep a few whole windows, never an entire
        # week's per-item price tape. Each instance releases its data with its connection.
        self._window = lru_cache(maxsize=8)(self._load_window)
        self._known = lru_cache(maxsize=8)(self._known_before)

    def _known_before(self, cutoff):
        receipts = {
            t: (n, f) for t, n, f in self.receipts if t + FIVE_KNOWN_S < cutoff and f < cutoff
        }
        suspects = quality.flag_suspects(
            ((t, n) for t, (n, _) in receipts.items()), self.cfg.suspect_share
        )
        return {t: max(t + FIVE_KNOWN_S, f) for t, (_, f) in receipts.items() if t not in suspects}

    def _load_window(self, start):
        prints = defaultdict(list)
        for t, item, low, vol in self.conn.execute(
            "SELECT ts,item_id,avg_low,low_vol FROM bucket_5m WHERE ts>=? AND ts<? AND ts % ?=0 "
            "AND avg_low>=1 AND low_vol>0 ORDER BY ts,item_id",
            (start, start + WINDOW, BUCKET_5M),
        ):
            if math.isfinite(low) and _integer(vol):
                prints[item].append((t, low, vol))
        return prints

    def _issue(self, ts, item_id):
        if (
            not _integer(ts)
            or ts < self.cfg.model_epoch
            or ts % HOUR
            or not _integer(item_id)
            or item_id <= 0
        ):
            raise ValueError("Expected a post-epoch whole-hour issue and a positive item ID")

    def exit_target(self, ts, item_id, bid, eligible_before=None):
        """Volume-weighted after-tax exit return in percent and latest required publication/receipt.

        The caller supplies its training cutoff for an as-of reconstruction of global coverage.
        All six exit clocks must be observable, and at least one buyer's bid must attract a sale.
        """
        self._issue(ts, item_id)
        if not _integer(bid) or bid <= 0:
            return None
        if eligible_before is not None and (not _integer(eligible_before) or eligible_before <= 0):
            raise ValueError("Expected a positive Unix-second training cutoff")
        cutoff = self.as_of if eligible_before is None else min(self.as_of, int(eligible_before))
        known = self._known(cutoff)
        start = int(ts) + HOLD
        grid = range(start, start + WINDOW, BUCKET_5M)
        if any(t not in known for t in grid):
            return None
        prints = self._window(start).get(int(item_id), ())
        volume = sum(v for _, _, v in prints)
        if not volume:
            return None
        after_tax = sum(
            net_proceeds(math.floor(low), item_id in self.exempt) * v for _, low, v in prints
        )
        return 100 * (after_tax / (int(bid) * volume) - 1), max(known[t] for t in grid)

    def coverage(self, ts):
        """Whether both half-hour windows can be scored, independently of any paper fill."""
        if not _integer(ts) or ts < self.cfg.model_epoch or ts % HOUR:
            raise ValueError("Expected a post-epoch hourly issue")
        known = self._known(self.as_of)
        entry = range(ts, ts + WINDOW, BUCKET_5M)
        exit_grid = range(ts + HOLD, ts + HOLD + WINDOW, BUCKET_5M)
        gaps = {
            "missing_entry_bars": sum(t not in known for t in entry),
            "missing_exit_bars": sum(t not in known for t in exit_grid),
        }
        return {
            **gaps,
            "available_at": None
            if any(gaps.values())
            else max(known[t] for t in (*entry, *exit_grid)),
        }

    def settle(self, ts, item_id, reference_low, buy_limit):
        """Settle one independent ticket. The unlisted hold occupies capital but no GE offer."""
        self._issue(ts, item_id)
        ts, item_id = int(ts), int(item_id)
        bid, qty = terms(reference_low, buy_limit)
        ticket = {"ts": ts, "item_id": item_id, "bid": bid, "qty": qty}
        if not qty:
            return {**ticket, "status": "unfunded"}
        exit_start = ts + HOLD
        gates = self.coverage(ts)
        if gates["available_at"] is None:
            return {**ticket, **gates, "status": "unknown_coverage"}
        bought = sold = proceeds = gross = 0
        buy_minutes = exit_minutes = WINDOW // 60
        entry_fills = []
        for t, price, volume in self._window(ts).get(item_id, ()):
            if price <= bid:
                take = min(qty - bought, volume // 10)
                if take:
                    bought += take
                    entry_fills.append((t + BUCKET_5M, take))
                if bought == qty:
                    buy_minutes = (t + BUCKET_5M - ts) // 60
                    break
        if bought:
            for t, price, volume in self._window(exit_start).get(item_id, ()):
                take = min(bought - sold, volume // 10)
                unit = math.floor(price)
                proceeds += take * net_proceeds(unit, item_id in self.exempt)
                gross += take * unit
                sold += take
                if sold == bought:
                    exit_minutes = (t + BUCKET_5M - exit_start) // 60
                    break
        else:
            exit_minutes = 0
        inventory = bought - sold
        cash = proceeds - bought * bid
        reserved = HOLD // 60 + exit_minutes if bought else buy_minutes
        return {
            **ticket,
            **gates,
            "status": "scored",
            "bought": bought,
            "sold": sold,
            "entry_fills": entry_fills,
            "inventory": inventory,
            "inventory_at_cost_gp": inventory * bid,
            "reserved_gp": qty * bid,
            "unspent_gp": (qty - bought) * bid,
            "sale_proceeds_gp": proceeds,
            "tax_gp": gross - proceeds,
            "realized_matched_gp": cash + inventory * bid,
            "net_cash_flow_gp": cash,
            "buy_minutes": buy_minutes,
            "exit_minutes": exit_minutes,
            "offer_minutes": buy_minutes + exit_minutes,
            "reserved_minutes": reserved,
        }
