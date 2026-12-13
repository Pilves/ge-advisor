"""Separate forecast error on identical picks from changes to the chosen orders.

Use the existing two-hour targets, evaluated at the actual quantities selected by
each ranker. Selection uses the shared cash and family constraints. Settlement is
isolated for each ticket, as in training. It is not a funded account return.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.merchant_groups import model
from ml.merchant_groups.report import PERIODS
from ml.merchant_training import REFERENCE, ROUNDS, key, replay
from ml.merchant_training.replay import CAPITAL, SLOTS
from ml.ranker_refit_build import write_json
from ml.resale import labels
from ml.roundtrip import managed, selection
from ml.roundtrip.market import DAY, STEP, Market, digest, midnight
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.quotes import path_for, read_day


def decisions(actions, rates):
    """Choose one funded opening board per menu before reading any outcomes."""
    if (
        not actions.index.equals(pd.RangeIndex(len(actions)))
        or not actions.index.equals(rates.index)
        or not np.isfinite(rates.to_numpy(dtype=float)).all()
        or not (actions.cost == actions.bid * actions.qty).all()
        or actions.duplicated(["ts", "item_id", "qty"]).any()
    ):
        raise ValueError("Invalid or unaligned candidate prices, sizes or scores")
    marked = pd.DataFrame(False, index=actions.index, columns=rates.columns)
    for _, rows in actions.groupby("ts", sort=True):
        for name in rates:
            data = rows.assign(rate=rates.loc[rows.index, name]).reset_index(drop=True)
            picks = selection.choices(data, CAPITAL, SLOTS, frozenset(), {})
            selected = rows.iloc[[i for i, _ in picks]]
            if (
                len(picks) > SLOTS
                or selected.cost.sum() > CAPITAL
                or selected.family.duplicated().any()
                or (selected.qty > selected.buy_limit).any()
            ):
                raise ValueError("Unfunded or conflicting choices")
            marked.loc[selected.index, name] = True
    return marked


def settled(market, factory, chosen, cutoff):
    """Censor whole menus when the archive cannot support a completed target."""
    if (chosen.ts % HORIZON != 30).any() or chosen.empty:
        raise ValueError("Expected initial menus of the two-hour blocks")
    ts = chosen.ts.to_numpy()
    where = market.five.index(ts)[:, None] + np.arange(HORIZON // STEP)
    if where.min() < 0 or where.max() >= len(market.five.seen):
        raise ValueError("Outside the available trading archive")
    receipts = market.five.seen[where]
    keep = ((receipts > 0) & (receipts < cutoff)).all(axis=1) & (ts + HORIZON < cutoff)
    terms = chosen.loc[keep, list(labels.TERMS)].assign(available=receipts[keep].max(axis=1))
    if terms.empty:
        return terms
    # Different policies can select the same item at different sizes. Measure
    # each distinct order once, with the original manager and fill scenarios.
    level = terms.groupby(["ts", "item_id"]).cumcount()
    parts = []
    for _, frame in terms.groupby(level):
        outcome = labels.measure(market, factory, frame, cutoff)
        outcome.index = frame.index
        parts.append(outcome)
    targets = pd.concat(parts).sort_index()
    pd.testing.assert_frame_equal(targets[list(terms)], terms, check_exact=True)
    return targets


def score(actions, data, models):
    spread = (actions.qty * actions.unit_profit).to_numpy()
    costs = actions.cost.to_numpy()
    rates, guesses = {}, {}
    for name, predictor in models.items():
        gp, hours, pending = model.terms(predictor, data, spread, costs)
        rates[name] = gp / (hours + 0.25 * pending)
        guesses[name] = gp
    return pd.DataFrame(rates), pd.DataFrame(guesses)


def evaluate(rows, guesses):
    gp = (rows.qty * rows.unit_profit * rows.gain - rows.qty * rows.bid * rows.damage).to_numpy()
    if not len(gp) or not rows.index.equals(guesses.index):
        raise ValueError("Need one prediction per chosen order")
    error = guesses.to_numpy() - gp
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite prediction error")
    return dict(
        orders=len(gp),
        menus=int(rows.ts.nunique()),
        items=int(rows.item_id.nunique()),
        stake_gp=int((rows.qty * rows.bid).sum()),
        actual_gp=float(gp.sum()),
        uncapped_gp=float(rows.uncapped.sum()),
        predicted_gp=float(guesses.sum()),
        bias_gp=float(error.mean()),
        mae_gp=float(np.mean(np.abs(error))),
        rmse_gp=float(np.sqrt((error**2).mean())),
        losing_targets=int((gp < 0).sum()),
        hours=float(rows.occupied.sum()),
        mean_pending=float(rows.pending.mean()),
    )


def compare(targets, picks, estimates):
    """Each column compares models on a common set or on each model's own choices."""
    if (
        not targets.index.equals(picks.index)
        or not targets.index.equals(estimates.index)
        or not picks.columns.equals(estimates.columns)
        or not picks.any(axis=1).all()
    ):
        raise ValueError("Different selections and predictions")
    baseline = picks[REFERENCE]
    results = {}
    for name in picks:
        own = picks[name]
        item = targets[["ts", "item_id"]]
        common_items = item[baseline].merge(item[own], validate="one_to_one")
        results[name] = dict(
            original_picks=evaluate(targets[baseline], estimates.loc[baseline, name]),
            own_picks=evaluate(targets[own], estimates.loc[own, name]),
            own_scored_by_original=evaluate(targets[own], estimates.loc[own, REFERENCE]),
            shared_orders=int((own & baseline).sum()),
            shared_items=len(common_items),
        )
    return results


def run(tape, quotes, reference, folder, period, variants):
    base, models, checks, _ = replay.load(reference, folder)
    models = {key(0, k): models[key(0, k)] for k in ROUNDS}
    if variants:
        from ml.merchant_stacks import replay as stack_replay

        _, sizes, proof, _ = stack_replay.load(reference, variants)
        if sizes.pop("original") != models[REFERENCE]:
            raise ValueError("Different original model")
        models.update(sizes)
        checks.update(proof)
    start, stop = map(midnight, PERIODS[period])
    market = Market(tape)
    signature = digest(tape / "manifest.json")
    if (
        json.loads((quotes / "quotes.json").read_bytes()) != {"market": signature, "stride": STEP}
        or not max(market.meta["reconstruct_before"], base["fit"]["cutoff"])
        <= start
        < stop
        <= market.stop
    ):
        raise ValueError("Use the original test archive after training")
    factory = managed.wrapper(market, stop)
    selections, forecasts, observed = [], [], []
    menus, recorded, sources = 0, 0, {}
    for day in range(start, stop, DAY):
        panel = path_for(quotes, day)
        frame = read_day(panel, day, STEP)
        sources[panel.name] = digest(panel)
        eligible = (frame.ts % HORIZON == 30) & (frame.ts + HORIZON < stop)
        actions, data = model.candidates(
            market, frame.loc[eligible].reset_index(drop=True), base, CAPITAL, SLOTS
        )
        if actions.empty:
            continue
        rates, guesses = score(actions, data, models)
        selected = decisions(actions, rates)
        chosen = actions.loc[selected.any(axis=1)]
        menus += int(actions.ts.nunique())
        if chosen.empty:
            continue
        truth = settled(market, factory, chosen, stop)
        if truth.empty:
            continue
        recorded += int(truth.ts.nunique())
        selections.append(selected.loc[truth.index])
        forecasts.append(guesses.loc[truth.index])
        observed.append(truth)
        print(panel.name, len(chosen), len(truth), flush=True)
    target = pd.concat(observed, ignore_index=True)
    report = compare(
        target, pd.concat(selections, ignore_index=True), pd.concat(forecasts, ignore_index=True)
    )
    return dict(
        period=period,
        start=start,
        stop=stop,
        models=checks,
        panels=sources,
        market=signature,
        capital=CAPITAL,
        slots=SLOTS,
        scales=list(labels.SCALES),
        horizon=HORIZON,
        menus=menus,
        measured_menus=recorded,
        unique_orders=len(target),
        last_receipt=int(target.available.max()),
        results=report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("market", "quotes", "reference", "models", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--period", choices=tuple(PERIODS), required=True)
    parser.add_argument("--stacks", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(
        args.out,
        run(args.market, args.quotes, args.reference, args.models, args.period, args.stacks),
    )
