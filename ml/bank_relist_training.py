"""Fit on dated native residual lots and grade 30-minute listing decisions on later lots."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor import reference_data
from ge_advisor.engine.tax import net_proceeds
from ml import bank_relist_model as model
from ml import potion_patience_labels as labels
from ml.ranker_refit_build import write_json
from ml.selloff_execution import _records
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

STEP = model.HALF_HOUR
WIDTH = model.BUCKET
AGES = (5, 9, 17, 33, 49)  # Half-hour clocks after the original bid.
FIT_AT = 1795219200  # Nov 21 00:00 UTC
CHECK_AT = 1795737600  # Nov 27 00:00 UTC


def whole_bars(start, end):
    return range((start // WIDTH + 1) * WIDTH, end - WIDTH + 1, WIDTH)


def group_rows(row, records, receipts, exempt, cutoff, counts):
    bank = row.ts + 4 * STEP
    grid = whole_bars(row.ts, bank)
    if any(t not in receipts for t in grid):
        counts["missing_initial_execution_tape"] += 1
        return
    bars = [(t, records[row.item_id, t]) for t in grid if (row.item_id, t) in records]
    bought, release = labels._bid(row, bars)
    if not bought:
        counts["no_buy"] += 1
        return
    sold = sum(
        bar.high.volume // 2
        for t, bar in bars
        if t >= release + labels.REACTION and bar.high and bar.high.price >= row.ask
    )
    held = max(0, bought - sold)
    if not held:
        counts["sold_out_on_first_ask"] += 1
        return
    seen = max(receipts[t] for t in grid)
    counts["original_lots_with_residual"] += 1
    for age in AGES:
        decision = row.ts + age * STEP
        terminal = decision + 2 * STEP
        if seen >= decision or terminal >= cutoff:
            counts["immature_or_late_original_fill_evidence"] += 1
            continue
        entry = model.lot_features(
            decision, row.item_id, row.bid, row.ask, held, records, receipts, exempt
        )
        if entry is None:
            counts["missing_prior_market_evidence"] += 1
            continue
        tape = whole_bars(decision, terminal)
        if any(t not in receipts for t in tape):
            counts["missing_future_execution_tape"] += 1
            continue
        known_at = max(terminal, *(receipts[t] for t in tape))
        if known_at >= cutoff:
            counts["immature_future_receipt"] += 1
            continue

        # Both hypothetical equal-length asks begin at their own half-hour clock.
        def sold_in(start):
            return min(
                held,
                sum(
                    bar.high.volume // 2
                    for t in whole_bars(start, start + STEP)
                    if (bar := records.get((row.item_id, t)))
                    and bar.high
                    and bar.high.price >= row.ask
                ),
            )

        # Keep shares and price evidence separate. Only a common mark values unsold inventory.
        latest = (terminal - labels.FIVE_KNOWN_S - 1) // WIDTH * WIDTH
        terminal_mark = None
        for t in range(latest, latest - 24 * WIDTH, -WIDTH):
            if receipts.get(t, terminal) >= terminal:
                continue
            bar = records.get((row.item_id, t))
            if bar and bar.low:
                terminal_mark = min(row.bid, net_proceeds(math.floor(bar.low.price), exempt))
                break
        if terminal_mark is None:
            counts["no_terminal_mark"] += 1
            continue
        earlier, later = sold_in(decision), sold_in(decision + STEP)
        values, entry_mark = entry
        margin = net_proceeds(row.ask, exempt) - terminal_mark
        yield dict(
            issue=row.ts,
            item_id=row.item_id,
            age_steps=age,
            decision=decision,
            known_at=known_at,
            held=held,
            now_units=earlier,
            later_units=later,
            now_gp=earlier * margin,
            later_gp=later * margin,
            entry_spread=net_proceeds(row.ask, exempt) - entry_mark,
            net_ask=net_proceeds(row.ask, exempt),
            **values,
        )


def samples(files, market, cutoff):
    counts = Counter()
    collected = []
    exempt = reference_data.load_tax_exempt()
    keys = ["ts", "item_id", "qty_S1", "bid", "ask"]
    prior = None
    with open_snapshot(market, market_only=True) as db:
        receipts = labels._receipts(db, cutoff)
        for file in sorted(files):
            offers = pd.read_parquet(file, columns=keys).rename(columns={"qty_S1": "qty"})
            if offers.empty:
                continue
            if (
                offers.duplicated(["ts", "item_id"]).any()
                or (offers.ts % STEP != 30).any()
                or (offers[["qty", "bid", "ask"]] <= 0).any().any()
                or (prior is not None and offers.ts.min() <= prior)
            ):
                raise ValueError(f"Bad or overlapping native issue terms in {file}")
            prior = offers.ts.max()
            counts["native_bids"] += len(offers)
            counts["issue_clocks"] += offers.ts.nunique()
            ids = sorted(set(map(int, offers.item_id)))
            first, final = (
                int(offers.ts.min()) - 24 * WIDTH - WIDTH,
                int(offers.ts.max()) + (max(AGES) + 2) * STEP,
            )
            records = _records(db, ids, first, min(final, cutoff))
            for parts in offers.itertuples(index=False):
                collected.extend(
                    group_rows(parts, records, receipts, parts.item_id in exempt, cutoff, counts)
                )
    return pd.DataFrame(collected), dict(counts)


def grade(data, fitted):
    rows = data.copy()
    if rows.empty or rows.issue.min() < fitted["cutoff"]:
        raise ValueError("Diagnostic bids must follow the training cutoff")
    target = rows.now_units.div(rows.held) - rows.later_units.div(rows.held)
    x = rows[list(model.FEATURES)].to_numpy()
    raw = (x - fitted["center"]) / fitted["scale"]
    prob = np.clip(fitted["intercept"] + raw @ fitted["coef"], -1.0, 1.0)
    rows["picks_now"] = prob * rows.held * rows.entry_spread > 0
    rows["selected_gp"] = np.where(rows.picks_now, rows.now_gp, rows.later_gp)
    rows["flow_now"] = (rows.recent_fill_fraction > 0) & (rows.entry_spread > 0)
    rows["flow_gp"] = np.where(rows.flow_now, rows.now_gp, rows.later_gp)
    rows["partial"] = (rows.now_units.between(0, rows.held, inclusive="neither")) | (
        rows.later_units.between(0, rows.held, inclusive="neither")
    )
    rows["issue_date"] = pd.to_datetime(rows.issue, unit="s", utc=True).dt.date.astype(str)

    def totals(part):
        against_earlier = part.selected_gp - part.now_gp
        against_flow = part.selected_gp - part.flow_gp
        earlier_only = part.picks_now & ~part.flow_now
        later_only = ~part.picks_now & part.flow_now
        return dict(
            decisions=len(part),
            lots=len(part[["issue", "item_id"]].drop_duplicates()),
            list_now=int(part.picks_now.sum()),
            prior_flow_list_now=int(part.flow_now.sum()),
            partial_rows=int(part.partial.sum()),
            gains_vs_earlier=int((against_earlier > 0).sum()),
            losses_vs_earlier=int((against_earlier < 0).sum()),
            model_gp_over_common_mark=int(part.selected_gp.sum()),
            always_now_gp_over_common_mark=int(part.now_gp.sum()),
            always_later_gp_over_common_mark=int(part.later_gp.sum()),
            prior_flow_gp_over_common_mark=int(part.flow_gp.sum()),
            model_minus_prior_flow_gp=int(against_flow.sum()),
            model_now_flow_wait_decisions=int(earlier_only.sum()),
            model_now_flow_wait_gp=int(against_flow[earlier_only].sum()),
            model_wait_flow_now_decisions=int(later_only.sum()),
            model_wait_flow_now_gp=int(against_flow[later_only].sum()),
            model_minus_earlier_gp=int(against_earlier.sum()),
            partial_model_minus_earlier_gp=int(against_earlier[part.partial].sum()),
        )

    return dict(
        all=totals(rows),
        by_issue_day={k: totals(v) for k, v in rows.groupby("issue_date")},
        signed_fraction_mae=float(np.abs(prob - target).mean()),
        zero_fraction_mae=float(np.abs(target).mean()),
        signed_fraction_rmse=float(np.sqrt(((prob - target) ** 2).mean())),
        zero_fraction_rmse=float(np.sqrt((target**2).mean())),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "grade"])
    parser.add_argument("--quotes", nargs="+", required=True, type=Path)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--rows", type=Path, help="Optional private row-level parquet")
    args = parser.parse_args()
    outputs = [args.report] + ([args.rows] if args.rows else [])
    if args.mode == "fit":
        outputs.append(args.model)
    inputs = [args.market, *args.quotes] + ([args.model] if args.mode == "grade" else [])
    if len(set(p.resolve() for p in [*inputs, *outputs])) != len(inputs) + len(outputs):
        parser.error("Use distinct data, model and report paths")
    scope = FIT_AT if args.mode == "fit" else CHECK_AT
    rows, counts = samples(args.quotes, args.market, scope)
    provenance = dict(
        market_sha256=digest(args.market), quotes_sha256={f.name: digest(f) for f in args.quotes}
    )
    if args.mode == "fit":
        if rows.empty:
            raise ValueError("No verifiable training rows")
        fitted = model.fit(rows, FIT_AT)
        fitted.update(provenance)
        write_json(args.model, fitted)
        positive = int((rows.now_units > rows.later_units).sum())
        negative = int((rows.now_units < rows.later_units).sum())
        report = dict(
            supported_decisions=len(rows),
            supported_lots=len(rows[["issue", "item_id"]].drop_duplicates()),
            positive=positive,
            negative=negative,
            ties=len(rows) - positive - negative,
            first_issue=int(rows.issue.min()),
            last_issue=int(rows.issue.max()),
            latest_label=int(rows.known_at.max()),
        )
    else:
        fitted = json.loads(args.model.read_text())
        report = grade(rows, fitted)
    if args.rows:
        rows.to_parquet(args.rows, index=False)
    write_json(
        args.report, dict(**report, counts=counts, **provenance, model_sha256=digest(args.model))
    )


if __name__ == "__main__":
    main()
