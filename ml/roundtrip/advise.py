"""One offline decision on a dated Wiki checkpoint. No account or game writes."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ge_advisor import ge_bridge, ignore_list, screener, settings
from ge_advisor.engine.tax import break_even_ask, unit_profit
from ml.roundtrip import owner
from ml.roundtrip.market import HOUR, STEP, Market
from ml.roundtrip.model import validate
from ml.roundtrip.quotes import FIELDS, STALE, Screen
from ml.roundtrip.selection import choices, family, options
from ml.roundtrip.wallet import EXEMPT
from ml.snapshots import open_snapshot

ASSETS = Path(__file__).resolve().parents[1] / "artifacts"
PINS = {
    "roundtrip-20261202.json": ("4ed91a40056ad45421a374abe6f48f71b0d0cb613dd46352ba9a3437ffd59fa4"),
    "roundtrip-fills-20261202.json": (
        "eaea96154433be5af4aa7bbcd39ff42ab917bb9ec6c80c6a5eb61f475d5db2aa"
    ),
    "roundtrip-passive-20261202.json": (
        "9e6fb3030a0e4ef396a5ca47d0ee80314b23226ad7ac70e934fc8a319badff38"
    ),
}


def _bundled(name):
    raw = (ASSETS / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError(f"{name} does not match the tested weights")
    return json.loads(raw)


def load(*, passive=False, market_only=False):
    """Load verified weights. The owner's arrival model only applies to session bids."""
    if passive:
        return _bundled("roundtrip-passive-20261202.json"), None
    owner_fills = None if market_only else _bundled("roundtrip-fills-20261202.json")
    return _bundled("roundtrip-20261202.json"), owner_fills


@dataclass(frozen=True)
class Budget:
    """The sizing budget, spendable funds and observed restrictions at a decision."""

    capital: int
    cash: int
    slots: int = 8
    free: int | None = None
    members: bool = True
    blocked: frozenset[int] = frozenset()
    used: dict[int, int] = field(default_factory=dict)
    ignored: frozenset[int] = frozenset()

    def __post_init__(self):
        if self.free is None:
            object.__setattr__(self, "free", self.slots)
        if (
            not 0 <= self.cash <= self.capital <= settings.MAX_GP
            or self.capital == 0
            or not 1 <= self.slots <= (8 if self.members else 3)
            or not 0 <= self.free <= self.slots
            or any(q < 0 for q in self.used.values())
            or any(
                type(q) is not int
                for q in (self.cash, self.capital, self.slots, self.free, *self.used.values())
            )
        ):
            raise ValueError("Check available capital, free slots and used allowances")

    def restrict(self, market_db, account_db, ts):
        """Apply the app's account blocks from an explicit contemporaneous checkpoint."""
        params = replace(settings.load_params("session"), members=self.members, slots=self.slots)
        with open_snapshot(market_db, account_db) as conn:
            observed = ge_bridge.load(conn, ts)
            latest = conn.execute("SELECT max(received_at) FROM ge_bridge_events").fetchone()[0]
            if (latest and latest > ts) or (observed and observed["checked_at"] > ts):
                raise ValueError("Use an account checkpoint from the decision time or earlier")
            blocked = screener.active_buy_items(conn, ts) | screener.held_item_ids(
                conn, ts, params.hold_no_rebuy_h
            )
            ignored = ignore_list.ids(conn)
            used = self.used.copy()
            # These quantities are broadcast to every member of a verified group.
            # Do not charge a purchase four times, or twice if also supplied by hand.
            for item, qty in screener.load_limit_used(conn, ts).items():
                key = family(item)
                used[key] = max(used.get(key, 0), qty)
            free = min(self.free, screener.free_slots(conn, params, ts))
            cash = self.cash
            if observed and observed["total_cash_known"]:
                cash = min(cash, observed["bank_cash"] + observed["inventory_cash"])
        return replace(
            self,
            cash=cash,
            free=free,
            ignored=self.ignored | ignored,
            blocked=self.blocked | {family(i) for i in blocked},
            used=used,
        )


def limits(entries):
    """Manual entries are per item, before broadcasting to allowance families."""
    used = Counter()
    for item, qty in entries:
        if item <= 0 or qty < 0:
            raise ValueError("Expected a positive item ID and a nonnegative quantity")
        used[family(item)] += qty
    return dict(used)


def _sell_now(market, fits, ts, rows):
    """Only a diagnostic. The market after the purchase is still unknown."""
    frame = pd.DataFrame(
        [{"ts": ts, "item_id": r["item_id"], "qty": r["qty"], "price": r["ask"]} for r in rows]
    )
    x, valid = owner.placement_features(market, frame, "sell")
    probabilities = owner.predict(fits["heads"]["sell"], x)
    for row, p, supported in zip(rows, probabilities, valid, strict=True):
        row["p_first_sell_10m_if_posted_now"] = round(float(p), 5) if supported else None


def plan(market: Market, ts: int, model, budget: Budget, *, fills=None):
    """Score only the current menu. The returned orders make no changes to the wallet."""
    validate(model)
    if ts < model["fit"]["cutoff"] or ts < market.meta["reconstruct_before"]:
        raise ValueError("Decision precedes the fit cutoff or recorded history")
    if fills is not None and (
        ts < fills["cutoff"]
        or fills["horizon"] != owner.HORIZON
        or model["fit"]["execution"] != "queue"
        or set(fills["heads"]) != set(owner.SIDES)
    ):
        raise ValueError("Unsupported owner placement model or future training cutoff")
    known = market.five.known(ts, 6 * HOUR)
    start = market.five.start + int(known[-1]) * STEP if len(known) else None
    if start is None or ts - start > STALE:
        raise ValueError("Stale market checkpoint for this time. Supply a newer one or use --at")
    stamp, entries = market.catalogue(ts)
    allowed = {i: name for i, name, members, _ in entries if budget.members or not members}
    report = {
        "at": datetime.fromtimestamp(ts, UTC).isoformat(),
        "market_receipt": int(market.five.seen[known[-1]]),
        "catalogue_receipt": stamp,
        "training_cutoff": model["fit"]["cutoff"],
        "execution": model["fit"]["execution"],
        "owner_cutoff": fills["cutoff"] if fills else None,
        "empty_bid_minutes": 10 if model["fit"]["execution"] == "queue" else 20,
        "carry_minutes": model["fit"].get("carry_minutes", 0),
        "capital": budget.capital,
        "cash": budget.cash,
        "slot_share": budget.capital // budget.slots,
        "free_slots": budget.free,
        "committed": 0,
        "picks": [],
    }
    if not budget.free or not budget.cash:
        return report
    frame = pd.DataFrame.from_records(Screen(market).rows(ts), columns=FIELDS)
    frame = frame.loc[frame.item_id.isin(allowed.keys() - budget.ignored)]
    if frame.empty:
        return report
    actions = options(market, frame, model, budget.capital, budget.slots, fills=fills)
    selected = choices(actions, budget.cash, budget.free, budget.blocked, budget.used, "priority")
    if not selected:
        return report
    picked = actions.iloc[[i for i, _ in selected]].itertuples(index=False)
    for r, (_, remaining) in zip(picked, selected, strict=True):
        item, qty, bid, ask = r.item_id, r.qty, r.bid, r.ask
        profit = unit_profit(bid, ask, item in EXEMPT)
        if profit != r.unit_profit or profit <= 0:
            raise ValueError("Quote violates the current tax rule")
        report["committed"] += qty * bid
        report["picks"].append(
            {
                "item_id": item,
                "name": allowed[item],
                "qty": qty,
                "remaining_limit": remaining,
                "bid": bid,
                "ask": ask,
                "cost": qty * bid,
                "above_slot_share": qty * bid > report["slot_share"],
                "break_even_ask": break_even_ask(bid, item in EXEMPT),
                "unit_profit": profit,
                "net_if_all_sold": qty * profit,
                "expected_bought_units": round(float(qty * (r.sold + r.held)), 3),
                "expected_sold_units": round(float(qty * r.sold), 3),
                "expected_held_units": round(float(qty * r.held), 3),
                "expected_occupied_minutes": round(float(r.hours * 60), 1),
                "expected_marked_gp": round(r.gp),
                "expected_markdown_gp": round(qty * bid * r.held * r.markdown),
                "expected_gp_per_occupied_hour": round(r.rate),
                "ranking_score": round(r.priority),
            }
        )
        pick = report["picks"][-1]
        pick.update(
            p_any_purchase=round(r.p_buy, 5),
            p_any_sale_2h=round(r.p_sale, 5),
            p_bought_and_cleared_2h=round(r.p_closed, 5),
            p_stock_left_2h=round(r.p_pending, 5),
        )
        if fills is not None:
            pick.update(
                p_market_purchase=round(r.market_p_buy, 5),
                p_first_buy_10m_if_posted_now=(
                    round(r.owner_p_buy, 5) if pd.notna(r.owner_p_buy) else None
                ),
            )
    if fills is not None:
        _sell_now(market, fills, ts, report["picks"])
    return report
