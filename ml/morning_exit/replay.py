"""Choose morning prices on the evening boards, then use the original overnight settlement.

An alternative ask changes the after-tax margin along with the sale threshold. All
strategies share identical overnight bids and filled counts. A hindsight upper bound
is computed only after every executable listing has been fixed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine.tax import unit_profit
from ml.morning_exit import features, pricing
from ml.morning_exit.__main__ import ARMS, issue
from ml.morning_exit.clock import BARS, BUY, DAY, DECIDE, FIRST_SALE, GRACE, START, STEP
from ml.morning_exit.ladder import LEVELS, RULES
from ml.morning_exit.tape import night
from ml.overnight import grade, model, outcomes
from ml.overnight.menu import CAPITALS
from ml.roundtrip.market import Market, digest, midnight
from ml.roundtrip.wallet import EXEMPT, mark_price

ALTERNATIVES = ("own", "public", "value")
PREDICTED = ("fixed_best", "learned", "learned_fwd", "argmax", "anchor_planned")


def purchases(market, at, selected, participation):
    """Simulated cancellation counts. The public prices used to quote have a stricter clock."""
    grid = market.five
    first = grid.index(at)
    if first < 0 or first + BUY > len(grid.seen) or not selected.ts.eq(at).all():
        raise ValueError("Incomplete purchase window or mismatched evening")
    ix = slice(first, first + BUY)
    receipts = grid.seen[ix]
    deadlines = at + (np.arange(BUY) + 1) * STEP + GRACE
    visible = (receipts > 0) & (receipts < deadlines)
    bars = grid.bars[ix, [market.index[i] for i in selected.item_id]]
    traded = (bars["low"] > 0) & (bars["low"] <= selected.bid.to_numpy())
    volume = np.where(visible[:, None] & traded, bars["lv"], 0)
    return outcomes.buy_path(
        volume, selected.qty.to_numpy(), selected.buy_limit.to_numpy(), participation
    )


def decisions(offers, units, public, menu, fitted):
    """Evaluate every executable policy from the same public observations and own fills."""
    if (
        public.marks is not None
        or (public.receipts >= public.at + DECIDE).any()
        or (public.starts >= public.at + DECIDE - STEP).any()
    ):
        raise ValueError("Remove future bars and marks before pricing")
    table = features.build(offers, units, public, menu, EXEMPT)
    primary = fitted["primary"]
    d = primary["decision"]
    rule, threshold = d["default"], d["delta"]
    prediction = pricing.predict(primary, table)
    levels = {name: pricing.default_level(table, name) for name in RULES}
    levels["fixed_best"] = levels[rule]
    for name, anchor, margin in (
        ("learned", rule, threshold),
        ("learned_fwd", rule, d["delta_forward"]),
        ("argmax", rule, 0.0),
        ("anchor_planned", "planned", threshold),
    ):
        levels[name], _ = pricing.decide(table, prediction["value"], anchor, margin)
    for name in ALTERNATIVES:
        if name in fitted:
            values = pricing.predict(fitted[name], table)["value"]
            levels[name], _ = pricing.decide(table, values, rule, threshold)
    for label, choice in levels.items():
        levels[label] = np.where(units > 0, choice, 0)
    return table, levels, prediction


def alternatives(offers, table):
    """Flatten every ladder to ordinary offers with the correct integer tax."""
    rows = offers.iloc[np.repeat(np.arange(len(offers)), len(LEVELS))].reset_index(drop=True)
    rows["ask"] = table.asks.ravel()
    rows["unit_profit"] = [
        unit_profit(int(b), int(a), i in EXEMPT)
        for i, b, a in zip(rows.item_id, rows.bid, rows.ask, strict=True)
    ]
    if not np.array_equal(rows.unit_profit / rows.bid, table.margin.ravel()):
        raise ValueError("Candidate margin is inconsistent with scalar taxing")
    return rows


def different_sales(market, at, positions, units, sale_share):
    """Independent scalar settlement when purchase and sale participation differ."""
    idx, on_time, stats = outcomes.window(market, at)
    marks = {i: mark_price(market, stats["complete_at"], i) for i in positions.item_id.unique()}
    records = []
    for order, bought in zip(positions.itertuples(), units, strict=True):
        sold = volume = 0
        finish = BARS if bought else BUY
        if bought:
            item = market.index[order.item_id]
            for i in range(FIRST_SALE, BARS):
                if not on_time[i]:
                    continue
                bar = market.five.bars[idx.start + i, item]
                if bar["high"] >= order.ask:
                    volume += int(bar["hv"])
                    sold = min(int(bought), volume * sale_share // 100)
                    if sold == bought:
                        finish = i + 1
                        break
        remaining = int(bought) - sold
        basis = remaining * order.bid
        marked = min(basis, remaining * marks[order.item_id])
        gain = sold * order.unit_profit
        records.append(
            (
                int(bought),
                sold,
                remaining,
                basis,
                marked,
                gain,
                gain + marked - basis,
                finish * STEP,
            )
        )
    return pd.DataFrame(
        records,
        columns=("bought", "sold", "held", "basis", "marked", "realized", "gp", "occupied_s"),
    )


def settle(market, at, offers, table, capture, units):
    """Settle through the original simulator and independently check quantities and GP."""
    rows = alternatives(offers, table)
    paths, coverage = outcomes.settle(market, at, rows, (capture,))
    executed = paths[capture]
    if not np.array_equal(executed.bought, np.repeat(units, len(LEVELS))):
        raise ValueError("The settled offer did not reproduce the observed fill")
    original, _ = outcomes.settle(market, at, offers, (capture,))
    control = executed.iloc[:: len(LEVELS)].set_axis(offers.index)
    pd.testing.assert_frame_equal(original[capture], control, check_exact=True)
    if capture == 10:
        for rate in outcomes.TEST:
            extra = different_sales(market, at, rows, executed.bought, rate)
            if rate == capture:
                pd.testing.assert_frame_equal(executed, extra, check_exact=True)
            else:
                paths[rate] = extra
    return paths, coverage


def settlement_rows(offers, boards, levels, table, execution, marks, capture, rate):
    """Make one original-format account per board and sale rule, with an item-level audit."""
    take = len(LEVELS) * np.arange(len(offers))
    chosen = table.asks[np.arange(len(offers)), levels["fixed_best"]]
    for policy, indices in levels.items():
        asks = table.asks[np.arange(len(offers)), indices]
        path = execution.iloc[take + indices].set_axis(offers.index)
        bought = path.bought.to_numpy()
        if (asks[bought == 0] != offers.ask.to_numpy()[bought == 0]).any():
            raise ValueError("An unfilled order was repriced")
        orders = offers[["item_id", "capital", "bid", "qty", "depth", "ask"]].rename(
            columns={"ask": "planned_ask"}
        )
        details = orders.join(path)
        details["ask"] = asks
        details["level"] = np.where(bought > 0, np.array(LEVELS)[indices], "unfilled")
        details["mark"] = marks
        details["sym"] = path.realized + path.held * (marks - offers.bid)
        details["changed"] = asks != offers.ask
        details["off_default"] = (bought > 0) & (asks != chosen)
        for (capital, arm), board in boards.items():
            summary = grade.summary(board, path, capital)
            data = details.loc[board.index]
            info = dict(
                capital=capital,
                board=arm,
                participation=capture,
                sale_participation=rate,
                policy=policy,
            )
            summary.update(
                **info,
                changed=int(data.changed.sum()),
                off_default=int(data.off_default.sum()),
                gp_symmetric=int(data.sym.sum()),
                unsold_listings=summary["fills"] - summary["sales"],
            )
            yield summary, data


def evening(market, at, control, fitted):
    """Use one independent set of predictions for rows that occur on several boards."""
    frame, scored, earlier = issue(market, at, control)
    if not len(frame) or at + DECIDE + (BARS - BUY) * STEP > market.stop:
        raise ValueError("Need a nonempty evening and its complete morning")
    boards = {
        (capital, arm): model.pick(scored.loc[scored.capital == capital], arm)
        for capital in CAPITALS
        for arm in ARMS
    }
    selected = sorted({i for board in boards.values() for i in board.index})
    offers = frame.loc[selected]
    visible = night(market, at, frame.item_id.unique())
    primary = fitted["primary"]
    wallets, details = [], []
    for capture in outcomes.TEST:
        units = purchases(market, at, offers, capture)
        for board in boards.values():
            if not board.empty:
                index = offers.index.get_indexer(board.index)
                pricing.checked_board(primary, board, units[index], visible, frame)
        table, executable, _ = decisions(offers, units, visible, frame, fitted)
        paths, stats = settle(market, at, offers, table, capture, units)
        marks = np.array([mark_price(market, stats["complete_at"], i) for i in offers.item_id])
        for rate, path in paths.items():
            policies = executable
            if capture == rate:
                # The upper bound uses the first best distinct level, with the evening plan first.
                gp = path.gp.to_numpy().reshape(table.asks.shape)
                best = np.where(table.distinct, gp, np.iinfo(np.int64).min).argmax(axis=1)
                policies = dict(executable, oracle=best)
            for summary, rows in settlement_rows(
                offers, boards, policies, table, path, marks, capture, rate
            ):
                summary.update(at=at)
                wallets.append(summary)
                if rate == capture:
                    details.append(
                        rows.assign(
                            at=at,
                            participation=capture,
                            board=summary["board"],
                            policy=summary["policy"],
                        )
                    )
    clock = dict(
        at=at,
        **earlier,
        **stats,
        public_count=len(visible.starts),
        current_count=int((visible.starts >= at).sum()),
        latest_public=int(visible.receipts.max(initial=0)),
        selected=len(offers),
    )
    return clock, wallets, pd.concat(details).rename_axis("row").reset_index()


def evaluate(market, control, fitted, start, stop):
    """Read closed, post-training evenings. Keep periods independent."""
    if (
        start % DAY
        or stop % DAY
        or stop <= start
        or start < max(control["fit"]["cutoff"], market.meta["reconstruct_before"])
        or stop - DAY + START + outcomes.HORIZON > int(market.five.seen.max())
        or set(fitted) not in ({"primary"}, {"primary", *ALTERNATIVES})
    ):
        raise ValueError("Need complete post-training UTC entry dates and compatible variants")
    for name, fit in fitted.items():
        pricing.validate(fit)
        if (
            fit["fit"]["cutoff"] != control["fit"]["cutoff"]
            or fit["fit"].get("variant") != name
            or fit["decision"] != fitted["primary"]["decision"]
            or "fold" in fit["fit"]
            or (name == "primary" and fit["features"] != list(features.PRIMARY))
        ):
            raise ValueError("Use the matching morning and evening models for this cutoff")
    records, positions, clocks = [], [], []
    for at in range(start + START, stop, DAY):
        clock, rows, orders = evening(market, at, control, fitted)
        records.extend(rows)
        positions.append(orders)
        clocks.append(clock)
        print(at, len(rows), len(orders), flush=True)
    return dict(
        start=start,
        stop=stop,
        coverage=clocks,
        nights=records,
        decision=fitted["primary"]["decision"],
    ), pd.concat(positions, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--evening-model", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--sensitivities", type=Path, help="Optional directory of all three alternatives"
    )
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True, help="Exclusive evening date")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    positions = args.out.with_suffix(".parquet")
    if args.out.suffix != ".json" or args.out.exists() or positions.exists():
        parser.error("Choose a fresh JSON result and parquet companion")
    control = json.loads(args.evening_model.read_bytes())
    files = {"primary": args.model}
    if args.sensitivities is not None:
        files.update({k: args.sensitivities / (k + ".json") for k in ALTERNATIVES})
    result, orders = evaluate(
        Market(args.archive),
        control,
        {k: json.loads(p.read_bytes()) for k, p in files.items()},
        args.start,
        args.stop,
    )
    with positions.open("xb") as stream:
        orders.to_parquet(stream, index=False)
    result.update(
        control=digest(args.evening_model),
        archive=digest(args.archive / "manifest.json"),
        weights={k: digest(f) for k, f in files.items()},
        positions=digest(positions),
    )
    with args.out.open("x") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
