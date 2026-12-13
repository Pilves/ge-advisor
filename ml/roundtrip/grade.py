"""Matched, continuous wallet replays for native, item frequency, sizing and ML."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine.tax import net_proceeds
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import path_for, read_day
from ml.roundtrip.score import check_pair
from ml.roundtrip.selection import baseline, choose
from ml.roundtrip.wallet import EXEMPT, Wallet, mark_price

ARMS = ("native", "frequency", "rule", "rate")
SESSION = 3 * HOUR


def contrast(result, native):
    """Paired UTC-day resampling, plus a fixed-path single-item concentration check."""
    days = np.array(result["daily_gp"]) - native["daily_gp"]
    rng = np.random.default_rng(28)
    means = rng.choice(days, size=(10000, len(days))).mean(axis=1)
    # Same-wallet days are dependent. Resample circular two-day blocks as a sensitivity.
    starts = rng.integers(len(days), size=(10000, (len(days) + 1) // 2, 1))
    blocks = days[(starts + np.arange(2)) % len(days)].reshape(len(starts), -1)
    block_means = blocks[:, : len(days)].mean(axis=1)
    items = set(result["by_item"]) | set(native["by_item"])
    item_best = max(
        (result["by_item"].get(i, 0) - native["by_item"].get(i, 0) for i in items),
        default=0,
    )
    per_day = native["available_hours"] / len(days)
    return {
        "gp": int(days.sum()),
        "wins": int((days > 0).sum()),
        "per_available": float(days.mean() / per_day),
        "paired_95": np.quantile(means / per_day, [0.025, 0.975]).tolist(),
        "two_day_block_95": np.quantile(block_means / per_day, [0.025, 0.975]).tolist(),
        "without_best_item_gp": int(days.sum()) - max(0, item_best),
        "without_best_day_gp": int(days.sum() - max(0, days.max())),
    }


def closing_sale(market, account, terminal):
    """Optional further half-hour liquidation. Kept separate from the primary mark.

    End the outstanding bids and post up to one sale per slot. Each position already
    owns a slot. No new positions, each sale takes at most 10% of the printed volume.
    """
    g = market.five
    stock = account.holdings()
    if (
        len(stock) > account.slots
        or terminal + 1800 > market.stop
        or not (g.seen >= terminal + 1800).any()
    ):
        raise ValueError("Check closing slots and half-hour follow-up")
    equity = account.equity(market, terminal + 30)
    cash_change = equity["cash"] + equity["escrow"] - account.capital
    remaining = marked = occupied = 0
    for item, h in stock.items():
        qty = h["units"]
        j = market.index[item]
        for ts in range(terminal, terminal + 1800, STEP):
            if not qty:
                break
            occupied += STEP
            i = g.index(ts)
            if not 0 < g.seen[i] < ts + STEP + 30:
                continue
            low, vol, _, _ = g.bars[i, j].item()
            if ts == terminal:
                # The mark and decision are thirty seconds into this interval.
                vol = vol * (STEP - 30) // STEP
            n = min(qty, vol // 10)
            cash_change += n * net_proceeds(int(low), item in EXEMPT)
            qty -= n
        remaining += qty
        mark = mark_price(market, terminal + 1800 + 30, item)
        marked += min(qty * mark, qty * h["cost_gp"] // h["units"])
    return {
        "gp": cash_change + marked,
        "cash_change": cash_change,
        "marked": marked,
        "units_left": remaining,
        "extra_occupied_s": occupied,
    }


def _run(accounts, market, menus, offered, start, end, stop, frequency):
    """Settle through end, allowing new bids only until two hours before stop."""
    for ts in range(start + 30, end + 30, STEP):
        for (_, arm), wallet in accounts.items():
            if ts > start + 30:
                wallet.advance(market, ts)
            wallet.equity(market, ts)
            if ts >= stop - HORIZON or not wallet.free or wallet.cash <= 0:
                continue
            args = wallet.cash, wallet.free, wallet.positions, wallet.used
            orders = []
            if arm in ("native", "frequency"):
                if ts in menus:
                    control = frequency if arm == "frequency" else None
                    orders = baseline(menus[ts], *args, control)
            elif ts in offered:
                orders = choose(offered[ts], *args, arm)
            # The archived manager consumes a screen opportunity even if stale
            # prices or insufficient liquidity leave no admissible order.
            wallet.place(ts, orders)
    for wallet in accounts.values():
        wallet.advance(market, end + 30, final=end == stop)


def _session_summary(records, slots):
    """Each three-hour test starts with fresh funds. Sum changes, never balances."""
    n = len(records)
    available = n * slots * SESSION / HOUR
    profit = np.array([r["gp"] for r in records])
    occupied = sum(r["occupied_s"] for r in records)
    items = Counter()
    for r in records:
        items.update(r["by_item"])
    return {
        "sessions": n,
        "negative_sessions": int((profit < 0).sum()),
        "mean_gp": float(profit.mean()),
        "median_gp": float(np.median(profit)),
        "p10_gp": float(np.quantile(profit, 0.1)),
        "mean_final_cash": sum(r["cash"] for r in records) / n,
        "mean_held_cost": sum(r["basis"] for r in records) / n,
        "mean_drawdown": sum(r["drawdown"] for r in records) / n,
        "realized": sum(r["realized"] for r in records),
        "gp": int(profit.sum()),
        "daily_gp": profit.reshape(-1, DAY // SESSION).sum(axis=1).tolist(),
        "by_item": dict(items),
        "occupied_s": occupied,
        "available_hours": available,
        "per_available": float(profit.sum() / available),
        "per_occupied": float(profit.sum() * HOUR / occupied) if occupied else None,
    }


def single_session(account, market, start, end):
    """Report one paper account using the actual duration of its test."""
    state = account.equity(market, end + 30)
    record = account.result([state])
    del record["daily_gp"], record["by_item"]
    available = account.slots * (end - start) / HOUR
    return {**record, "available_hours": available, "per_available": record["gp"] / available}


def play(
    market,
    quotes,
    actions,
    start,
    stop,
    capital,
    slots,
    frequency,
    captures,
    arms=ARMS,
    wallet_type=Wallet,
    *,
    unwind=False,
    sessions=False,
):
    if "native" not in arms or len(set(arms)) != len(arms) or not captures:
        raise ValueError("Use unique arms with a native control and at least one setting")
    if start % DAY or stop % DAY or start >= stop or start < market.meta["reconstruct_before"]:
        raise ValueError("Use full dated days with actual receipts")
    if stop > market.stop or not (market.five.seen >= stop).any():
        raise ValueError("Insufficient follow-up")
    if sessions and unwind:
        raise ValueError("Closing sale applies only to a continuous wallet")

    def fresh():
        return {(cap, arm): wallet_type(capital, slots, cap) for cap in captures for arm in arms}

    accounts = fresh()
    daily = {k: [] for k in accounts}
    for day in range(start, stop, DAY):
        frames = read_day(path_for(quotes, day), day, STEP)
        choices = pd.read_parquet(path_for(actions, day))
        if not choices.empty and (
            not choices.ts.between(day, day + DAY, inclusive="left").all()
            or not (choices.ts % STEP == 30).all()
            or choices.duplicated(["ts", "item_id", "bid", "ask", "qty"]).any()
            or not (choices.cost == choices.qty * choices.bid).all()
        ):
            raise ValueError("Invalid daily actions")
        # The view at any clock contains only that decision's proposals and predictions.
        menus = dict(iter(frames.groupby("ts", sort=False)))
        offered = dict(iter(choices.groupby("ts", sort=False)))
        length = SESSION if sessions else DAY
        for t in range(day, day + DAY, length):
            if sessions:
                accounts = fresh()
            end = t + length
            _run(accounts, market, menus, offered, t, end, end if sessions else stop, frequency)
            for key, wallet in accounts.items():
                last = wallet.equity(market, end + 30)
                daily[key].append({**last, "drawdown": wallet.drawdown})
        print(
            path_for(quotes, day).stem, {str(k): d[-1]["gp"] for k, d in daily.items()}, flush=True
        )
    results = {}
    for cap in captures:
        group = {
            arm: _session_summary(daily[cap, arm], slots)
            if sessions
            else accounts[cap, arm].result(daily[cap, arm])
            for arm in arms
        }
        for arm in arms:
            if arm != "native":
                group[arm]["vs_native"] = contrast(group[arm], group["native"])
                if sessions:
                    group[arm]["vs_native"]["session_wins"] = sum(
                        a["gp"] > b["gp"]
                        for a, b in zip(daily[cap, arm], daily[cap, "native"], strict=True)
                    )
            if arm in ("rate", "priority", "public", "public_priority"):
                for reference in ("frequency", "rule"):
                    if reference in group:
                        group[arm]["vs_" + reference] = contrast(group[arm], group[reference])
            if arm in ("rate", "priority") and "public" in group:
                reference = "public_priority" if arm == "priority" else "public"
                group[arm]["vs_public"] = contrast(group[arm], group[reference])
        for arm in arms:
            del group[arm]["by_item"]
            if unwind:
                group[arm]["closing_sale"] = closing_sale(market, accounts[cap, arm], stop)
        results[str(cap)] = group
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    engine = parser.add_mutually_exclusive_group()
    engine.add_argument("--capture", nargs="+", type=int)
    engine.add_argument("--managed", nargs="+", choices=("g0b", "0.5", "1.0"))
    wallet = parser.add_mutually_exclusive_group()
    wallet.add_argument("--closing-sale", action="store_true")
    wallet.add_argument("--sessions", action="store_true", help="fresh three-hour wallets")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads((args.actions / "scores.json").read_bytes())
    signature = digest(args.market / "manifest.json")
    model = json.loads(args.model.read_bytes())
    if (
        settings["model"] != digest(args.model)
        or settings["market"] != signature
        or json.loads((args.quotes / "quotes.json").read_bytes())
        != {
            "market": signature,
            "stride": 300,
        }
        or args.start < model["fit"]["cutoff"]
        or args.start < (settings["owner_cutoff"] or 0)
        or settings["carry_minutes"] != model["fit"].get("carry_minutes", 0)
    ):
        parser.error("Use matching model, market and chronological panels")
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON destination")
    frequency = {int(k): p for k, p in model["frequency"].items()}
    market = Market(args.market)
    wallet_type = Wallet
    if args.managed:
        from ml.roundtrip.managed import wrapper

        wallet_type = wrapper(market, args.stop)
    for day in range(args.start, args.stop, DAY):
        check_pair(path_for(args.quotes, day), path_for(args.actions, day), settings)
    arms = list(ARMS)
    if settings["carry_minutes"]:
        arms.append("priority")
    if settings["owner_model"]:
        arms.append("public")
        if settings["carry_minutes"]:
            arms.append("public_priority")
    grade = play(
        market,
        args.quotes,
        args.actions,
        args.start,
        args.stop,
        settings["capital"],
        settings["slots"],
        frequency,
        args.managed or args.capture or [2, 10, 20, 50],
        arms=arms,
        wallet_type=wallet_type,
        unwind=args.closing_sale,
        sessions=args.sessions,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {**settings, "start": args.start, "stop": args.stop, "results": grade})


if __name__ == "__main__":
    main()
