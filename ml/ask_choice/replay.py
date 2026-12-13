"""Price choice under the original fixed-price wallet and the same funded entry menus."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.ask_choice import registry, response
from ml.merchant.replay import paired
from ml.roundtrip import advise, grade, score, selection
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import DAY, HOUR, STEP, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import FIELDS, Screen, path_for
from ml.roundtrip.wallet import Wallet
from ml.selloff_trial import seal

POLICIES = ("original", "always", "exit", "joint")
ASK = dict(original="ask", always="lower", exit="chosen_ask", joint="chosen_ask")


def choose(table, wallet, policy):
    """Only the joint policy changes which stacks receive a slot."""
    rank = "joint" if policy == "joint" else "rate"
    chosen = selection.choices(table, wallet.cash, wallet.free, wallet.positions, wallet.used, rank)
    result = []
    for i, remaining in chosen:
        ask = int(table[ASK[policy]].iat[i])
        wallet.count["eligible"] += int(table.lower.iat[i] < table.ask.iat[i])
        wallet.count["cheaper"] += int(ask < table.ask.iat[i])
        result.append(
            selection.Offer(
                int(table.item_id.iat[i]),
                int(table.family.iat[i]),
                int(table.bid.iat[i]),
                ask,
                int(table.qty.iat[i]),
                int(remaining),
            )
        )
    return result


def group(market, model, actions):
    if actions.empty:
        return {}
    if (
        actions.duplicated(["ts", "item_id", "qty"]).any()
        or not actions.qty.between(2, actions.buy_limit).all()
        or not (actions.cost == actions.bid * actions.qty).all()
        or not np.isfinite(
            actions[["hours", "rate", "gp", "held", "sold", "markdown"]].to_numpy()
        ).all()
        or not np.allclose(actions.rate, actions.gp / actions.hours, rtol=1.0e-12, atol=1.0e-10)
    ):
        raise ValueError("Invalid passive offers")
    parts = []
    for _, block in actions.groupby(actions.ts // (2 * HOUR)):
        parts.append(response.extend(model, market, block))
    return dict(iter(pd.concat(parts, ignore_index=True).groupby("ts", sort=False)))


def wallets(capital, captures):
    return {(str(c), k): Wallet(capital, 8, c) for c in captures for k in POLICIES}


def run(books, market, menus, start, end, stop):
    """After the initial placement, settle before each opportunity to reinvest."""
    for ts in range(start + 30, end + 30, STEP):
        table = menus.get(ts)
        for (_, key), wallet in books.items():
            if ts > start + 30:
                wallet.advance(market, ts)
            wallet.equity(market, ts)
            if ts < stop - HORIZON and table is not None and wallet.cash and wallet.free:
                wallet.place(ts, choose(table, wallet, key))
    for wallet in books.values():
        wallet.advance(market, end + 30, final=end == stop)


def fixed_board(market, table, capital):
    """Compare identical successful and unsuccessful bids with no replacements."""
    if table is None:
        return None
    at = int(table.ts.iat[0])
    if not table.ts.eq(at).all() or at % grade.SESSION != 30:
        raise ValueError("Expected the first menu of a three-hour session")
    picks = selection.choices(table, capital, 8, set(), {}, "rate")
    if not picks:
        return None
    subset = table.iloc[[j for j, _ in picks]]
    report = {}
    for key in ("original", "always", "exit"):
        book = Wallet(capital, 8, 10)
        orders = choose(table, book, key)
        if len(orders) != len(picks):
            raise ValueError("Unmatched offer count")
        book.place(at, orders)
        for ts in range(at + STEP, at + HORIZON + STEP, STEP):
            book.advance(market, ts)
        z = book.equity(market, at + HORIZON)
        new = subset[ASK[key]] < subset.ask
        report[key] = dict(
            orders=len(orders),
            discounts=int(new.sum()),
            forecast_gp=float(np.where(new, subset.lower_gp, subset.gp).sum()),
            forecast_hours=float(np.where(new, subset.lower_hours, subset.hours).sum()),
            gp=z["gp"],
            basis=z["basis"],
            realized=z["realized"],
            occupied_s=z["occupied_s"],
            bought_gp=book.count["bought_gp"],
            filled=book.count["filled_bids"],
        )
    original = report["original"]
    for row in report.values():
        if (
            row["bought_gp"] != original["bought_gp"]
            or row["filled"] != original["filled"]
            or row["occupied_s"] > original["occupied_s"]
            or row["basis"] > original["basis"]
        ):
            raise ValueError("Paired board changed purchases or delayed a sale")
    return {"start": at, "results": report}


def summarize(books, history, market, stop, *, sessions):
    groups = {}
    for k, book in books.items():
        rows = history[k]
        if sessions:
            result = grade._session_summary(rows, 8)
            result.update(session_gp=[v["gp"] for v in rows], worst_gp=min(v["gp"] for v in rows))
            for field in (
                "bids",
                "filled_bids",
                "eligible",
                "cheaper",
                "bought_gp",
                "liquidated_basis_gp",
            ):
                result[field] = sum(v[field] for v in rows)
        else:
            result = book.result(rows)
            result["closing_sale"] = grade.closing_sale(market, book, stop)
        if (
            sum(result["daily_gp"]) != result["gp"]
            or sum(result["by_item"].values()) != result["gp"]
        ):
            raise ValueError("Unreconciled wallet")
        groups.setdefault(k[0], {})[k[1]] = result
    for g in groups.values():
        for key, row in g.items():
            for control in ("original", "always", "exit"):
                if key != control:
                    row["vs_" + control] = paired(row, g[control])
        for row in g.values():
            del row["by_item"]
    return groups


def historical(tape, quotes, actions, start, stop, captures=(2, 10, 20, 50)):
    market = Market(tape)
    model = registry.load()
    conf = json.loads((actions / "scores.json").read_bytes())
    signature = digest(tape / "manifest.json")
    capital = conf["capital"]
    if (
        conf
        != {
            "model": response.REFERENCE,
            "market": signature,
            "capital": capital,
            "slots": 8,
            "carry_minutes": 0,
            "owner_model": None,
            "owner_cutoff": None,
        }
        or json.loads((quotes / "quotes.json").read_bytes())
        != {"market": signature, "stride": STEP}
        or not max(model["fit"]["cutoff"], market.meta["reconstruct_before"])
        <= start
        < stop
        <= market.stop
        or start % DAY
        or stop % DAY
        or stop + 1800 > market.stop
        or not (market.five.seen >= stop + 1800).any()
        or not captures
        or len(set(captures)) != len(captures)
    ):
        raise ValueError(
            "Use full dated days of the pinned passive scores and matching quote panels"
        )
    steady = wallets(capital, captures)
    days = {key: [] for key in steady}
    sessions = {key: [] for key in steady}
    audit = []
    files = {}
    for day in range(start, stop, DAY):
        p = path_for(actions, day)
        score.check_pair(path_for(quotes, day), p, conf)
        files[p.name] = digest(p)
        proposals = pd.read_parquet(p)
        if (
            not (proposals.ts % STEP == 30).all()
            or not proposals.ts.between(day, day + DAY, inclusive="left").all()
        ):
            raise ValueError("Wrong offer times")
        menus = group(market, model, proposals)
        run(steady, market, menus, day, day + DAY, stop)
        for key, w in steady.items():
            days[key].append({**w.equity(market, day + DAY + 30), "drawdown": w.drawdown})
        for at in range(day, day + DAY, grade.SESSION):
            fresh = wallets(capital, captures)
            end = at + grade.SESSION
            run(fresh, market, menus, at, end, end)
            for key, w in fresh.items():
                sessions[key].append(
                    {
                        **w.equity(market, end + 30),
                        "drawdown": w.drawdown,
                        **{
                            k: w.count[k]
                            for k in (
                                "bids",
                                "filled_bids",
                                "eligible",
                                "cheaper",
                                "bought_gp",
                                "liquidated_basis_gp",
                            )
                        },
                    }
                )
            record = fixed_board(market, menus.get(at + 30), capital)
            if record:
                audit.append(record)
        print(p.name, flush=True)
    return dict(
        market=signature,
        reference=response.REFERENCE,
        model=registry.PIN,
        capital=capital,
        slots=8,
        scores=files,
        start=start,
        stop=stop,
        continuous=summarize(steady, days, market, stop, sessions=False),
        sessions=summarize(fresh, sessions, market, stop, sessions=True),
        paired_boards=audit,
    )


def forward(tape, start, stop):
    market = Market(tape)
    model = registry.load()
    if (
        start % HOUR
        or stop <= start
        or (stop - start) % grade.SESSION
        or start < max(model["fit"]["cutoff"], market.meta["reconstruct_before"])
        or stop > market.stop
        or not (market.five.seen >= stop).any()
    ):
        raise ValueError("Use complete three-hour sessions with dated receipts after training")
    baseline, _ = advise.load(passive=True)
    screen = Screen(market)
    records = []
    for t in range(start, stop, grade.SESSION):
        end = t + grade.SESSION
        frame = pd.DataFrame.from_records(
            (r for u in range(t + 30, t + HOUR, STEP) for r in screen.rows(u)), columns=FIELDS
        )
        blocks = list(score.batches(market, frame, baseline, 100_000_000, 8))
        menus = group(market, model, pd.concat(blocks, ignore_index=True)) if blocks else {}
        books = wallets(100_000_000, [10])
        run(books, market, menus, t, end, end)
        group_results = {
            k: grade.single_session(book, market, t, end) for (_, k), book in books.items()
        }
        records.append(
            dict(
                start=t,
                end=end,
                eligible_quotes=len(frame),
                nonempty_menus=int(frame.ts.nunique()),
                on_time_bars=sum(
                    int(0 < market.five.seen[market.five.index(u)] < u + STEP + 30)
                    for u in range(t, end, STEP)
                ),
                results=group_results,
            )
        )
        print(t, {k: v["gp"] for k, v in group_results.items()}, flush=True)
    return dict(
        market=digest(tape / "manifest.json"),
        reference=response.REFERENCE,
        model=registry.PIN,
        capital=100_000_000,
        slots=8,
        capture=10,
        sessions=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    historical_args = subs.add_parser("historical")
    historical_args.add_argument("--actions", type=Path, required=True)
    historical_args.add_argument("--quotes", type=Path, required=True)
    for p, clock in ((historical_args, midnight), (subs.add_parser("forward"), instant)):
        p.add_argument("market", type=Path)
        p.add_argument("--start", type=clock, required=True)
        p.add_argument("--stop", type=clock, required=True)
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a fresh JSON destination")
    if args.command == "historical":
        result = historical(args.market, args.quotes, args.actions, args.start, args.stop)
    else:
        result = forward(args.market, args.start, args.stop)
    seal(args.out, result)
    print(digest(args.out))


if __name__ == "__main__":
    main()
