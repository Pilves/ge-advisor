"""Fit and grade the fixed relist pricing menu on previously reconstructed native residuals."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds
from ge_advisor.reference_data import load_tax_exempt
from ml import bank_relist_price as price
from ml.bank_relist_training import CHECK_AT, FIT_AT, STEP, WIDTH, whole_bars
from ml.potion_catalogue import finished_potion_ids
from ml.potion_patience_labels import _receipts
from ml.ranker_refit_build import encode, write_json
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

OPTIONS = dict(
    loss="squared_error",
    max_iter=64,
    learning_rate=0.07,
    max_leaf_nodes=15,
    min_samples_leaf=80,
    l2_regularization=10,
    early_stopping=False,
    random_state=42,
)


def terminal_mark(end, item, bid, records, receipts, exempt):
    latest = (end - FIVE_KNOWN_S - 1) // WIDTH * WIDTH
    for t in range(latest, latest - 24 * WIDTH, -WIDTH):
        when = receipts.get(t)
        if when is not None and t + WIDTH <= when < end:
            bar = records.get((item, t))
            if bar and bar.low:
                return min(bid, net_proceeds(math.floor(bar.low.price), exempt))
    return None


def actions(state, records, receipts, exempt, cutoff):
    ts, item, qty, original = state.decision, state.item_id, state.held, state.ask
    end = ts + STEP
    grid = whole_bars(ts, end)
    if not grid or any(t not in receipts for t in grid):
        raise ValueError("Frozen eligible state has incomplete outcome coverage")
    known_at = max(end, *(receipts[t] for t in grid))
    if known_at >= cutoff or state.known_at >= cutoff or known_at > state.known_at:
        raise ValueError("Outcome outside frozen receipt window")
    menu = price.observations(ts, item, state.bid, original, qty, records, receipts, exempt)
    if not menu:
        raise ValueError("Frozen state lost predecision evidence")
    end_mark = terminal_mark(end, item, state.bid, records, receipts, exempt)
    future = [bar.high for t in grid if (bar := records.get((item, t))) and bar.high]
    for ask, vector, spread in menu:
        units = min(qty, sum(b.volume // 2 for b in future if b.price >= ask))
        if ask == original and (state.now_units != units or spread != state.entry_spread):
            raise ValueError("Original-ask execution or causal mark differs from the frozen study")
        yield (
            state.issue,
            item,
            ts,
            known_at,
            qty,
            state.bid,
            original,
            ask,
            spread,
            net_proceeds(ask, exempt),
            end_mark,
            units,
            1 / len(menu),
            state.recent_fill_fraction > 0 and state.entry_spread > 0,
            *vector,
        )


def harvest(states_path, quotes, market, fit):
    cutoff = FIT_AT if fit else CHECK_AT
    first_day, stop_day = (17, 21) if fit else (21, 24)
    dates = [f"2026-11-{d:02}" for d in range(first_day, stop_day)]
    if sorted(f.stem for f in quotes) != dates:
        raise ValueError("Quote dates differ from registered cohort")
    source = pd.read_parquet(states_path)
    if source.empty or source.duplicated(["issue", "item_id", "decision"]).any():
        raise ValueError("Missing or duplicate residual states")
    source["day"] = pd.to_datetime(source.issue, unit="s", utc=True).dt.strftime("%Y-%m-%d")
    if sorted(source.day.unique()) != dates or source.known_at.max() >= cutoff:
        raise ValueError("Residual state dates differ from registered cohort")
    rows = []
    exempt = load_tax_exempt()
    with open_snapshot(market, market_only=True) as db:
        receipts = _receipts(db, cutoff)
        for file in sorted(quotes):
            terms = pd.read_parquet(file, columns=["ts", "item_id", "bid", "ask"]).rename(
                columns={"ts": "issue"}
            )
            daily = source[source.day.eq(file.stem)].merge(
                terms, on=["issue", "item_id"], how="left", validate="many_to_one"
            )
            if daily.ask.isna().any():
                raise ValueError("Could not match an original issued quote")
            ids = sorted(map(int, daily.item_id.unique()))
            first = int(daily.decision.min()) - 25 * WIDTH
            last = int(daily.decision.max()) + STEP
            records = _records(db, ids, first, last)
            for s in daily.itertuples(index=False):
                rows.extend(actions(s, records, receipts, s.item_id in exempt, cutoff))
            del records
    cols = [
        "issue",
        "item_id",
        "decision",
        "known_at",
        "held",
        "bid",
        "original",
        "ask",
        "entry_spread",
        "net",
        "end_mark",
        "units",
        "weight",
        "eligible",
        *price.FEATURES,
    ]
    data = pd.DataFrame.from_records(rows, columns=cols)
    return data


def fit(rows):
    x = rows[list(price.FEATURES)].to_numpy()
    y = rows.units.div(rows.held).to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
        raise ValueError("Invalid features or volume labels")
    with threadpool_limits(limits=1):
        reg = HistGradientBoostingRegressor(**OPTIONS).fit(x, y, sample_weight=rows.weight)
        native = np.clip(reg.predict(x), 0, 1)
    model = dict(
        schema=price.SCHEMA,
        features=list(price.FEATURES),
        cutoff=FIT_AT,
        last_label_receipt=int(rows.known_at.max()),
        options=OPTIONS,
        **encode(reg),
    )
    parity = np.max(np.abs(native - np.array([price.predict(model, v) for v in x])))
    if parity != 0:
        raise ValueError(f"Portable score parity difference {parity}")
    return model, float(parity)


def counts(rows):
    states = rows.drop_duplicates(["issue", "item_id", "decision"])
    return dict(
        residual_lots=len(states.drop_duplicates(["issue", "item_id"])),
        states=len(states),
        action_rows=len(rows),
        eligible_states=int(states.eligible.sum()),
        single_price_states=int(rows.weight.eq(1).sum()),
        missing_terminal_mark_states=int(states.end_mark.isna().sum()),
        first_issue=int(rows.issue.min()),
        last_issue=int(rows.issue.max()),
        last_label_receipt=int(rows.known_at.max()),
    )


def grade(rows, model, potion_ids):
    price.validate(model, int(rows.decision.min()))
    raw = [price.predict(model, v) for v in rows[list(price.FEATURES)].to_numpy()]
    rows = rows.assign(raw=raw)
    decisions = []
    projected_states = 0
    for _, group in rows.groupby(["issue", "item_id", "decision"], sort=False):
        first = group.iloc[0]
        asks = group.ask.tolist()
        if asks != sorted(asks):
            raise ValueError("Menu order differs from scoring")
        estimated = price.nonincreasing(group.raw.tolist())
        projected_states += int(estimated != group.raw.tolist())
        group = group.assign(estimated=estimated)
        target = group.units.div(first.held).to_numpy()
        original = int(first.original)
        result = dict(
            issue=first.issue,
            item_id=first.item_id,
            eligible=bool(first.eligible),
            terminal_available=bool(pd.notna(first.end_mark)),
            learned_mse=float(np.mean((estimated - target) ** 2)),
            flow_mse=float(np.mean((group.recent_fill_fraction - target) ** 2)),
            learned_mae=float(np.mean(np.abs(estimated - target))),
            flow_mae=float(np.mean(np.abs(group.recent_fill_fraction - target))),
        )
        for name, frac in (
            ("original", None),
            ("flow", group.recent_fill_fraction),
            ("learned", estimated),
        ):
            ask = (
                original
                if frac is None
                else price.best_price(asks, frac, group.entry_spread, original, first.held)
            )
            q = group[group.ask.eq(ask)].iloc[0]
            result.update(
                {
                    name + "_gp": (q.net - q.end_mark) * q.units,
                    name + "_realized_gp": (q.net - q.bid) * q.units,
                    name + "_units": q.units,
                    name + "_below_cost": q.net < q.bid,
                    name + "_raised": ask > original,
                    name + "_cut": ask < original,
                }
            )
        decisions.append(result)
    decisions = pd.DataFrame(decisions)
    decisions["day"] = pd.to_datetime(decisions.issue, unit="s", utc=True).dt.strftime("%Y-%m-%d")

    def summarize(part):
        valid = part[part.terminal_available]
        info = {
            "states": len(part),
            "marked_states": len(valid),
            "distinct_lots": len(part.drop_duplicates(["issue", "item_id"])),
        }
        for policy in ("original", "flow", "learned"):
            for key in ("gp", "units", "realized_gp", "below_cost", "raised", "cut"):
                info[policy + "_" + key] = int(valid[policy + "_" + key].sum())
        for control in ("original", "flow"):
            delta = valid.learned_gp - valid[control + "_gp"]
            info["learned_minus_" + control] = int(delta.sum())
            info["win_loss_tie_vs_" + control] = [
                int(delta.gt(0).sum()),
                int(delta.lt(0).sum()),
                int(delta.eq(0).sum()),
            ]
        for method in ("flow", "learned"):
            info[method + "_fraction_rmse"] = float(np.sqrt(part[method + "_mse"].mean()))
            info[method + "_fraction_mae"] = float(part[method + "_mae"].mean())
        return info

    primary = decisions[decisions.eligible]
    return dict(
        all_states=summarize(decisions),
        flow_selected=summarize(primary),
        descriptive_flow_selected_potions=summarize(primary[primary.item_id.isin(potion_ids)]),
        descriptive_flow_selected_other_items=summarize(primary[~primary.item_id.isin(potion_ids)]),
        flow_selected_by_issue_day={k: summarize(v) for k, v in primary.groupby("day")},
        states_with_monotonic_projection=projected_states,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "grade"])
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--quotes", nargs="+", required=True, type=Path)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.states, *args.quotes, args.model, args.report, args.market]
    if len(set(p.resolve() for p in paths)) != len(paths):
        parser.error("Use distinct output and input paths")
    training = args.mode == "fit"
    rows = harvest(args.states, args.quotes, args.market, training)
    sources = dict(
        states_sha256=digest(args.states),
        market_sha256=digest(args.market),
        quotes_sha256={f.name: digest(f) for f in args.quotes},
    )
    report = counts(rows)
    if training:
        artifact, report["max_portable_prediction_error"] = fit(rows)
        write_json(args.model, {**artifact, **sources})
    else:
        with open_snapshot(args.market, market_only=True) as db:
            potion_ids = finished_potion_ids(dict(db.execute("SELECT item_id,name FROM items")))
        report.update(grade(rows, json.loads(args.model.read_bytes()), potion_ids))
    write_json(args.report, {**report, **sources, "model_sha256": digest(args.model)})


if __name__ == "__main__":
    main()
