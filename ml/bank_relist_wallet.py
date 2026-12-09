"""Chronological eight-slot replay for parking a slow listing, then relisting its owned units."""

import argparse
import hashlib
import json
import math
import tempfile
from collections import Counter
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from ge_advisor import reference_data
from ge_advisor.engine import max_order
from ge_advisor.engine.tax import net_proceeds
from ml import potion_wallet as base
from ml.potion_catalogue import finished_potion_ids
from ml.potion_patience_labels import BUCKET_5M, FIVE_KNOWN_S, HORIZON
from ml.ranker_refit_build import write_json
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

STEP = 1800
DAY = 86400
PRICE_ARMS = ("flow_price", "learned_price")
ARMS = ("native_short", "bank_fifo", "bank_model", "recent_flow", *PRICE_ARMS)


def sell_held(ts, item, ask, qty, records, receipts, exempt):
    """One passive attempt at the submitted ask. Each fill becomes spendable on its receipt."""
    end = ts + STEP
    grid, visible = base.receipt_clock(ts, end, receipts)
    remaining = qty
    events = []
    release = end
    for start in grid:
        bar = records.get((item, start))
        if not bar or not bar.high or bar.high.price < ask:
            continue
        sold = min(remaining, bar.high.volume // 2)
        if not sold:
            continue
        venue = start + BUCKET_5M
        events.append(
            base.Leg(visible(venue), venue, "sell", sold, sold * net_proceeds(ask, exempt))
        )
        remaining -= sold
        if not remaining:
            release = venue
            break
    events.append(base.Leg(visible(release), release, "release", 0, 0))
    return events


class BankWallet(base.Wallet):
    """Track where a parked lot came from and when its residual entered the bank."""

    def __init__(self, capital=base.CAPITAL, slots=base.SLOTS):
        super().__init__(capital, slots)
        self.parked = {}
        self.banked_lots = set()

    def _bank(self, order, when):
        item = order["item_id"]
        if item in self.parked or item in self.stock:
            raise ValueError("A new residual conflicts with stock already in the bank")
        super()._bank(order, when)
        origin = order.get("origin_ts", order["ts"])
        self.banked_lots.add((origin, item))
        self.parked[item] = (
            when,
            origin,
            item,
            order["bid"],
            order.get("original_ask", order["ask"]),
            order["family"],
            order["potion"],
        )

    def eligible(self, ts):
        return sorted(lot for lot in self.parked.values() if lot[0] + STEP <= ts)

    def choose(self, ts, arm, model, records, receipts, exempt):
        lots = self.eligible(ts)
        if not lots or len(self.pending) >= self.slots:
            return None, None
        if arm == "bank_fifo":
            return lots[0], None
        if arm == "bank_model":
            from functools import partial

            from ml.bank_relist_model import predict_increment

            predict = partial(predict_increment, model)
        elif arm in ("recent_flow", *PRICE_ARMS):
            from ml.bank_relist_flow import predict_increment as predict
        else:
            raise ValueError(f"Unknown relist choice {arm}")

        best = None
        best_score = 0.0
        for lot in lots:
            _, _, item, bid, ask, _, _ = lot
            qty = self.stock[item]["units"]
            score = predict(ts, item, bid, ask, qty, records, receipts, item in exempt)
            if score is not None and math.isfinite(score) and score > best_score:
                best, best_score = lot, score
        return best, best_score if best is not None else None

    def relist(self, ts, lot, score, records, receipts, exempt, *, chosen_ask=None):
        parked_at, origin, item, bid, original_ask, family, potion = lot
        ask = original_ask if chosen_ask is None else chosen_ask
        if (
            self.parked.get(item) != lot
            or ts < parked_at + STEP
            or len(self.pending) >= self.slots
            or any(o["family"] == family for o in self.pending.values())
        ):
            raise ValueError(
                "Relisting requires cooled, unlisted, owned stock and an available slot"
            )
        qty, cost = self.stock[item]["units"], self.stock[item]["cost"]
        if qty <= 0 or cost != qty * bid:
            raise ValueError("Parked lots must retain their original unit basis")
        events = sell_held(ts, item, ask, qty, records, receipts, item in exempt)
        order = dict(
            ts=ts,
            origin_ts=origin,
            parked_at=parked_at,
            item_id=item,
            bid=bid,
            ask=ask,
            qty=qty,
            family=family,
            potion=potion,
            escrow=0,
            proceeds=0,
            bought=qty,
            sold=0,
            units=qty,
            score=score,
        )
        if chosen_ask is not None:
            order["original_ask"] = original_ask
        del self.stock[item], self.parked[item]
        self._enqueue(order, events)


class MarketTape:
    def __init__(self, conn, start, final, receipts):
        self.conn = conn
        self.start = start
        self.final = final
        self.receipts = receipts
        self.loaded = set()
        self.records = {}

    def ensure(self, ids):
        new = set(ids) - self.loaded
        if new:
            self.records.update(_records(self.conn, sorted(new), self.start - DAY, self.final))
            self.loaded.update(new)

    def prior(self, ids, ts):
        # A scorer only sees records whose aggregate and original receipt were available by ts.
        grid = range((ts // BUCKET_5M - 25) * BUCKET_5M, ts, BUCKET_5M)
        return {
            (item, u): self.records[item, u]
            for u in grid
            if u + FIVE_KNOWN_S < ts and self.receipts.get(u, ts) < ts
            for item in ids
            if (item, u) in self.records
        }

    def inventory(self, wallet, ts, exempt):
        positions = {item: s.copy() for item, s in wallet.stock.items()}
        for order in wallet.pending.values():
            if order["units"]:
                item = order["item_id"]
                if item in positions:
                    raise ValueError("Conflicting owned lots during valuation")
                positions[item] = Counter(units=order["units"], cost=order["units"] * order["bid"])
        first = ts - DAY
        last = ((ts - FIVE_KNOWN_S - 1) // BUCKET_5M) * BUCKET_5M
        for item, stock in positions.items():
            stock["mark_gp"] = 0
            for u in range(last, first - 1, -BUCKET_5M):
                bar = self.records.get((item, u))
                if bar and bar.low and self.receipts.get(u, ts) < ts:
                    price = net_proceeds(math.floor(bar.low.price), item in exempt)
                    stock["mark_gp"] = min(stock["cost"], stock["units"] * price)
                    break
        return positions


def equity(wallet, tape, ts, exempt):
    positions = tape.inventory(wallet, ts, exempt)
    stock = sum(s["mark_gp"] for s in positions.values())
    basis = sum(s["cost"] for s in positions.values())
    parked = sum(s["cost"] for s in wallet.stock.values())
    escrow = sum(o["escrow"] for o in wallet.pending.values())
    return dict(
        ts=ts,
        equity_gp=wallet.cash + escrow + stock,
        cash_gp=wallet.cash,
        escrow_gp=escrow,
        held_basis_gp=basis,
        held_mark_gp=stock,
        banked_basis_gp=parked,
        free_slots=wallet.slots - len(wallet.pending),
    )


def summary(wallet, result, series, diagnostics):
    buy = [o for o in wallet.orders if "origin_ts" not in o]
    relist = [o for o in wallet.orders if "origin_ts" in o]
    while_banked = [o for o in buy if o["placed_while_banked"]]
    relist_proceeds = sum(o["proceeds"] for o in relist)
    relist_sold_cost = sum(o["sold"] * o["bid"] for o in relist)
    peak, worst = wallet.capital, 0
    worst_fraction = 0.0
    for point in series:
        peak = max(peak, point["equity_gp"])
        worst = max(worst, peak - point["equity_gp"])
        worst_fraction = max(worst_fraction, (peak - point["equity_gp"]) / peak)
    return dict(
        **result,
        **diagnostics,
        new_bids=len(buy),
        new_bids_filled=sum(o["bought"] > 0 for o in buy),
        bid_placements_while_banked=len(while_banked),
        filled_bids_placed_while_banked=sum(o["bought"] > 0 for o in while_banked),
        acquisition_gp_on_bids_placed_while_banked=sum(
            o["bought"] * o["bid"] for o in while_banked
        ),
        unique_lots_parked=len(wallet.banked_lots),
        unique_lots_relisted=len({(o["origin_ts"], o["item_id"]) for o in relist}),
        relist_attempts=len(relist),
        attempts_selling_units=sum(o["sold"] > 0 for o in relist),
        profitable_relist_attempts=sum(o["proceeds"] > o["sold"] * o["bid"] for o in relist),
        completed_relist_lots=sum(o["sold"] == o["qty"] for o in relist),
        relist_sold_units=sum(o["sold"] for o in relist),
        relist_sale_proceeds_gp=relist_proceeds,
        relist_sold_basis_gp=relist_sold_cost,
        realized_on_relist_gp=relist_proceeds - relist_sold_cost,
        relist_occupied_hours=sum(o["released"] - o["ts"] for o in relist) / 3600,
        max_banked_basis_at_decisions_gp=max(p["banked_basis_gp"] for p in series),
        max_held_basis_at_decisions_gp=max(p["held_basis_gp"] for p in series),
        max_sampled_drawdown_gp=worst,
        max_sampled_drawdown_fraction=worst_fraction,
        terminal_return_fraction=result["marked_gain_gp"] / wallet.capital,
    )


def active_potions(conn, decision):
    rows = conn.execute("SELECT item_id,name,updated_at FROM main.items").fetchall()
    if not rows or any(stamp is None or stamp >= decision for _, _, stamp in rows):
        raise ValueError("Selected catalogue lacks a strict predecision timestamp")
    return finished_potion_ids({item: name for item, name, _ in rows})


def run(source, stage, start, arm, model_path, detail_path=None, catalogues=()):
    account, market, path, speed = base.historical_screen()
    stop, final = start + 2 * DAY, start + 2 * DAY + HORIZON
    params = path.session_params({})
    if arm not in ARMS:
        raise ValueError("Unknown wallet arm")
    model, model_sha = None, None
    if arm in ("bank_model", "learned_price"):
        payload = model_path.read_bytes()
        model, model_sha = json.loads(payload), hashlib.sha256(payload).hexdigest()
        if model["cutoff"] >= start + 30:
            raise ValueError("The learned policy must be frozen before the first issue")

    wallet = BankWallet()
    exempt = reference_data.load_tax_exempt()
    series = []
    diagnostics = Counter()
    clocks = range(start + 30, stop, STEP)
    with (
        open_snapshot(source, market_only=True) as conn,
        closing(
            market.Market(
                source,
                stage,
                clocks[0],
                clocks[-1],
                receipts="auto",
                dated=True,
                catalogues=tuple(catalogues),
                until=final,
                baseline_days=params.baseline_days,
            )
        ) as sim,
    ):
        catalogue = None
        potions = set()
        receipts = base.labels._receipts(conn, final)
        tape = MarketTape(conn, start, final, receipts)
        for ts in clocks:
            # Closed-hour baselines change each hour. Retain the pure statistics cache
            # within that hour and release obsolete arrays before reading the next one.
            if (ts - clocks[0]) % 3600 == 0:
                speed.uninstall()
                speed.install()
            if not sim.advance(ts):
                raise ValueError(
                    f"No catalogue predates {ts}. Supply an earlier --catalogue snapshot."
                )
            if catalogue != sim.active:
                catalogue = sim.active
                potions = active_potions(sim.writer, ts)
            wallet.advance(ts)
            series.append(equity(wallet, tape, ts, exempt))
            pre_state = wallet.state(ts)
            # If a banked lot consumes a slot, measure whether the marginal eligible
            # native alternative could actually have been funded at this decision.
            if arm != "native_short" and pre_state[3] and wallet.eligible(ts):
                diagnostics["clocks_with_eligible_stock_and_slot"] += 1
                prior = tape.prior(wallet.parked, ts) if arm != "bank_fifo" else {}
                lot, score = wallet.choose(ts, arm, model, prior, receipts, exempt)
                if lot is not None:
                    if pre_state[0]:
                        rank, meta = account.screen(pre_state, ts, params, sim.cfg)
                        if meta.get("stale"):
                            raise ValueError(f"Stale alternative screen {ts}")
                        viable = [c for c in rank if c.selected and c.qty > 0]
                        diagnostics["relist_clocks_with_full_alternative_slate"] += (
                            len(viable) == pre_state[3]
                        )
                    chosen_ask = None
                    if arm in PRICE_ARMS:
                        from ml.bank_relist_price import choose_price

                        _, _, item, bid, original_ask, _, _ = lot
                        chosen_ask = choose_price(
                            arm,
                            model,
                            ts,
                            item,
                            bid,
                            original_ask,
                            wallet.stock[item]["units"],
                            prior,
                            receipts,
                            item in exempt,
                        )
                    wallet.relist(
                        ts, lot, score, tape.records, receipts, exempt, chosen_ask=chosen_ask
                    )
            state = wallet.state(ts)
            if state[0] and state[3]:
                ranked, meta = account.screen(state, ts, params, sim.cfg)
                if meta.get("stale"):
                    raise ValueError(f"Stale native screen {ts}")
                picks = [c for c in ranked if c.selected and c.qty > 0]
                tape.ensure(c.item_id for c in picks)
                for c in picks:
                    row = base.Ticket(ts, c.item_id, c.bid, c.ask, c.qty)
                    events = base.legs(
                        row,
                        tape.records,
                        receipts,
                        patient=False,
                        exempt=c.item_id in exempt,
                        bank_at_short=arm != "native_short",
                    )
                    wallet.place(
                        row,
                        max_order.selection_key(c),
                        c.numbers["limit_remaining"],
                        c.item_id in potions,
                        events,
                    )
                    wallet.orders[-1]["placed_while_banked"] = bool(wallet.parked)
            if (ts - clocks[0]) % (6 * 3600) == 0:
                print(f"{arm} completed issue clock {ts}", flush=True)
        for ts in range(stop + 30, final, STEP):
            wallet.advance(ts)
            series.append(equity(wallet, tape, ts, exempt))
        result = base.value(wallet, conn, receipts, exempt, final=final)
        series.append(equity(wallet, tape, final, exempt))
        if series[-1]["equity_gp"] != result["ending_marked_gp"]:
            raise ValueError("Independent terminal valuations disagree")
        stats = summary(wallet, result, series, diagnostics)
        if detail_path:
            write_json(
                detail_path,
                dict(
                    arm=arm,
                    orders=wallet.orders,
                    equity=series,
                    stock=tape.inventory(wallet, final, exempt),
                ),
            )
    return dict(
        arm=arm,
        issue_start=start,
        issue_stop=stop,
        valuation=final,
        issue_clocks=len(clocks),
        capital_gp=wallet.capital,
        slots=wallet.slots,
        market_sha256=digest(source),
        model_sha256=model_sha,
        result=stats,
        **({"additional_catalogues_sha256": [digest(p) for p in catalogues]} if catalogues else {}),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument(
        "--catalogue",
        type=Path,
        action="append",
        default=[],
        help="additional dated historical catalogue; repeat for multiple vintages",
    )
    parser.add_argument(
        "--start", type=date.fromisoformat, required=True, help="first of two UTC issue dates"
    )
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--model", type=Path, help="frozen JSON for the learned arm")
    parser.add_argument(
        "--detail", type=Path, help="optional private orders, inventory and equity trace"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    outputs = [x.resolve() for x in [args.out, args.detail] if x is not None]
    inputs = [x.resolve() for x in [args.market, args.model, *args.catalogue] if x is not None]
    if (
        (args.arm in ("bank_model", "learned_price") and args.model is None)
        or len(set(outputs)) < len(outputs)
        or set(outputs) & set(inputs)
    ):
        parser.error("Choose distinct output paths and provide the learned arm with a model")
    start = (args.start - date(1970, 1, 1)) // timedelta(days=1) * DAY
    with tempfile.TemporaryDirectory() as tmp:
        result = run(
            args.market, Path(tmp), start, args.arm, args.model, args.detail, args.catalogue
        )
    write_json(args.out, result)


if __name__ == "__main__":
    main()
