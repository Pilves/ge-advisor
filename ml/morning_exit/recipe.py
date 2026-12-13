"""Select the fixed rule and learn when a different morning price can improve on it.

Each candidate uses its own exact net margin. Score validation positions with the
same exported trees used to price orders. Save both held-out and expanding-window fits.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ml.exported_trees import raw_score
from ml.morning_exit import dataset, features, pricing
from ml.morning_exit.clock import PRIMARY, TRAIN_CAPTURES
from ml.morning_exit.ladder import LEVELS, RULES
from ml.ranker_refit_build import encode
from ml.roundtrip.market import digest, midnight

HYPER = dict(
    loss="squared_error",
    learning_rate=0.05,
    max_iter=300,
    max_leaf_nodes=15,
    min_samples_leaf=400,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=28,
)
VERSION = "v2"
BLOCKS = 5
ROW_CAP = 400_000  # Expected number of rows when sampling whole positions.
SEED = 28
# The other input sets are exploratory.
FILL_DERIVED = (
    *features.FILL,
    "o_stack_hours",
    "o_stack_vs_2h",
    "h_morn_hv_stack",
    "c_vol_2h",
    "c_vol_8h",
    "c_hist_vol",
)
VARIANTS = {
    "primary": features.PRIMARY,
    "own": (*features.PRIMARY, "x_own_share"),
    "public": (
        *(k for k in features.PRIMARY if k not in FILL_DERIVED),
        "o_stack_hours_q",
        "o_stack_vs_2h_q",
        "h_morn_hv_stack_q",
        "c_vol_2h_q",
        "c_vol_8h_q",
        "c_hist_vol_q",
    ),
    "value": features.PRIMARY,
}
LABELS = ["at", "row", "capture", "level", "ask", "valid", "distinct", "ask_margin", "gp", "s", "m"]


def constraints(names, sign):
    """scikit-learn `monotonic_cst`: +1 the head may not fall as the input rises, -1 not rise.

    `sign` is the head's own direction as the ask rises: -1 for the sold share, +1 for the
    markdown share. An input that rises with the ask gets that sign, one that falls with the
    ask the opposite, so each head is monotone along a position's ladder.
    """
    return [
        sign * (1 if k in features.RISING else -1 if k in features.FALLING else 0) for k in names
    ]


def fit_head(x, y, names, sign):
    with threadpool_limits(limits=1):
        cst = constraints(names, sign) if sign else None
        return HistGradientBoostingRegressor(monotonic_cst=cst, **HYPER).fit(x, y)


def fit(train, names, kind="heads"):
    """Estimators for one input set. `train` holds distinct-level rows only."""
    x = train[list(names)].to_numpy(dtype=np.float64)
    if kind == "value":
        target = (train.ask_margin * train.s - train.m).to_numpy()
        return {"value": fit_head(x, target, names, 0)}
    return {
        "sold": fit_head(x, train.s.to_numpy(), names, -1),
        "markdown": fit_head(x, train.m.to_numpy(), names, 1),
    }


def value(estimators, rows, names):
    """Predicted value per GP of cost from the estimators themselves.

    A cross-check only: decisions are taken from `pricing.predict` on the exported trees.
    """
    x = rows[list(names)].to_numpy(dtype=np.float64)
    if "value" in estimators:
        return estimators["value"].predict(x)
    sold = np.clip(estimators["sold"].predict(x), 0, 1)
    markdown = np.maximum(estimators["markdown"].predict(x), 0)
    return rows.ask_margin.to_numpy() * sold - markdown


class Grid:
    """Positions of a selection set as the `features.Table` the pricing code decides on.

    Rebuilt from cached table rows: the same ladder, the exact candidate margins and the inputs
    in their stored precision, which is the precision `features.build` returns.
    """

    def __init__(self, rows, names):
        levels = len(LEVELS)
        if (
            len(rows) % levels
            or not (rows.level.to_numpy().reshape(-1, levels) == np.arange(levels)).all()
        ):
            raise ValueError("Selection rows must hold whole ladders in order")
        shape = (-1, levels)
        self.rows = rows
        self.names = tuple(names)
        self.at = rows["at"].to_numpy().reshape(shape)[:, 0]
        self.gp = rows.gp.to_numpy().reshape(shape)
        x = rows[list(self.names)].to_numpy(dtype=np.float64)
        self.table = features.Table(
            rows.ask.to_numpy().reshape(shape),
            rows.valid.to_numpy().reshape(shape),
            rows.distinct.to_numpy().reshape(shape),
            rows.ask_margin.to_numpy().reshape(shape),
            x.reshape(len(rows) // levels, levels, len(self.names)),
            self.names,
        )

    def take(self, keep):
        return Grid(self.rows.loc[np.repeat(keep, len(LEVELS))], self.names)

    def rule_gp(self):
        """Total marked GP of every fixed rule over these positions."""
        each = np.arange(len(self.gp))
        return {r: int(self.gp[each, pricing.default_level(self.table, r)].sum()) for r in RULES}

    def best_rule(self):
        totals = self.rule_gp()
        return max(RULES, key=lambda r: (totals[r], -RULES.index(r)))  # ties to the earlier rule

    def policy_gp(self, predicted, rule, delta):
        """(total GP, positions moved off the default) of `pricing.decide` on these positions."""
        chosen, default = pricing.decide(self.table, predicted, rule, delta)
        each = np.arange(len(self.gp))
        return int(self.gp[each, chosen].sum()), int((chosen != default).sum())


def sample_rate(cache, nights):
    total = 0
    for at in nights:
        flags = pd.read_parquet(Path(cache) / f"rows-{at}-train.parquet", columns=["distinct"])
        total += int(flags.distinct.sum())
    if not total:
        raise ValueError("No price levels for training")
    return min(1.0, ROW_CAP / total), total


def load(cache, nights, rate, names):
    """(training rows, selection grid). Sampling keeps or drops whole positions, per evening."""
    capital, capture = PRIMARY
    train, select = [], []
    columns = sorted({*LABELS, "capital", "offer_depth", *names})
    for at in nights:
        rows = pd.read_parquet(Path(cache) / f"rows-{at}-train.parquet", columns=columns)
        chosen = (rows.capital == capital) & (rows.offer_depth == 5) & (rows.capture == capture)
        select.append(rows.loc[chosen])
        draws = np.random.default_rng([SEED, at]).random(len(rows) // len(LEVELS))
        keep = np.repeat(draws < rate, len(LEVELS)) & rows.distinct.to_numpy()
        train.append(rows.loc[keep])
    return pd.concat(train, ignore_index=True), Grid(pd.concat(select, ignore_index=True), names)


def validate_blocks(train, grid, names, pairs, cutoff, label):
    """Score each validation block with weights and a default rule fitted on `pairs[block]`.

    Returns (scores, the blocks' exported weights). A block is decided by `pricing.predict` and
    `pricing.decide` on its exported trees, so a validation decision is the decision `quote`
    takes with those weights. The estimators' own predictions must agree to 1e-9.
    """
    scores, folds = [], []
    for number, (held, known) in enumerate(pairs, 1):
        inside = train["at"].isin(known).to_numpy()
        seen = grid.take(np.isin(grid.at, known))
        check = grid.take(np.isin(grid.at, held))
        estimators = fit(train.loc[inside], names)
        rule = seen.best_rule()
        meta = dict(
            cutoff=cutoff,
            version=VERSION,
            variant="primary",
            fold=f"{label}-{number}",
            validated_on=[int(t) for t in held],
            fitted_on=[int(t) for t in known],
            rows=int(inside.sum()),
        )
        decision = dict(default=rule, delta=None, delta_forward=None)
        fold = export(estimators, names, decision, meta, check.rows)
        predicted = pricing.predict(fold, check.table)["value"]
        own = value(estimators, check.rows, names).reshape(predicted.shape)
        if np.abs(predicted - own).max(initial=0.0) > 1e-9:
            raise ValueError("Portable pricing and the estimators disagree on a validation block")
        row = dict(
            nights=[int(t) for t in held],
            trained_on=len(known),
            rows=int(inside.sum()),
            default=rule,
            planned_gp=check.rule_gp()["planned"],
            positions=len(check.gp),
            by_delta={},
        )
        for delta in pricing.DELTAS:
            gp, switched = check.policy_gp(predicted, rule, delta)
            row["by_delta"]["never" if delta is None else repr(delta)] = dict(
                gp=gp, switched=switched
            )
        scores.append(row)
        folds.append(fold)
        print(
            "block",
            len(held),
            "nights, default",
            rule,
            "moved at 0:",
            row["by_delta"]["0.0"]["switched"],
            "of",
            row["positions"],
            flush=True,
        )
    return scores, folds


def pick_delta(scores):
    """Highest summed out-of-fold GP. Ties go to the larger threshold (fewer switches)."""
    totals = {}
    for delta in pricing.DELTAS:
        key = "never" if delta is None else repr(delta)
        totals[key] = sum(block["by_delta"][key]["gp"] for block in scores)
    order = list(pricing.DELTAS)
    best = max(order, key=lambda d: (totals["never" if d is None else repr(d)], order.index(d)))
    return best, totals


def export(estimators, names, decision, meta, check):
    """Portable weights. `check` rows must score identically through the exported trees."""
    heads = {name: encode(est) for name, est in estimators.items()}
    x = check[list(names)].to_numpy(dtype=np.float64)
    worst = 0.0
    for name, est in estimators.items():
        worst = max(worst, float(np.abs(raw_score(heads[name], x) - est.predict(x)).max()))
    if worst > 1e-9:
        raise ValueError(f"Exported trees disagree with the estimator by {worst}")
    weights = dict(
        schema=pricing.SCHEMA,
        ladder=pricing.LADDER,
        features=list(names),
        heads=heads,
        decision=decision,
        fit=dict(meta, portable_max_abs_error=worst),
    )
    pricing.validate(weights)
    return weights


def train(inputs, cache, cutoff, variants=("primary",)):
    used, skipped = dataset.complete_evenings(inputs, cutoff, cache)
    if len(used) < BLOCKS:
        raise ValueError("Need at least five complete training evenings")
    nights = [info["at"] for info in used]
    rate, distinct_rows = sample_rate(cache, nights)
    everything = sorted({k for v in variants for k in VARIANTS[v]})
    rows, grid = load(cache, nights, rate, everything)
    print("rows", len(rows), "of", distinct_rows, "selection positions", len(grid.gp), flush=True)
    blocks = [list(map(int, b)) for b in np.array_split(np.array(nights), BLOCKS)]
    names = VARIANTS["primary"]
    held_out = [(b, [t for t in nights if t not in b]) for b in blocks]
    forward = [(blocks[i], [t for b in blocks[:i] for t in b]) for i in range(1, BLOCKS)]
    out_of_fold, folds = validate_blocks(rows, grid, names, held_out, cutoff, "oof")
    chained, more = validate_blocks(rows, grid, names, forward, cutoff, "fwd")
    folds += more
    delta, totals = pick_delta(out_of_fold)
    delta_forward, forward_totals = pick_delta(chained)
    rule = grid.best_rule()
    decision = dict(default=rule, delta=delta, delta_forward=delta_forward)
    meta = dict(
        archive=digest(Path(inputs) / "tape" / "manifest.json"),
        cutoff=cutoff,
        version=VERSION,
        captures=list(TRAIN_CAPTURES),
        hyperparameters=HYPER,
        row_cap=ROW_CAP,
        sample_rate=rate,
        distinct_rows=distinct_rows,
        rows=len(rows),
        nights=used,
        skipped=skipped,
        catalogue_fallback_nights=sum(info["catalogue_after_evening"] for info in used),
        last_issue=nights[-1],
        last_receipt=max(info["last_receipt"] for info in used),
        last_catalogue=max(info["catalogue"] for info in used),
        blocks=blocks,
        selection=dict(
            capital=PRIMARY[0],
            participation=PRIMARY[1],
            depth=5,
            positions=len(grid.gp),
            rule_gp=grid.rule_gp(),
        ),
        out_of_fold=dict(blocks=out_of_fold, totals=totals),
        forward=dict(blocks=chained, totals=forward_totals),
    )
    check = rows.sample(n=min(len(rows), 20_000), random_state=SEED)
    fitted = {}
    for variant in variants:
        kind = "value" if variant == "value" else "heads"
        estimators = fit(rows, VARIANTS[variant], kind)
        fitted[variant] = export(
            estimators, VARIANTS[variant], decision, dict(meta, variant=variant), check
        )
        print("fitted", variant, flush=True)
    return fitted, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cutoff", type=midnight, required=True)
    parser.add_argument("--out", type=Path, required=True, help="folder for <variant>.json")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()
    if "primary" not in args.variants or len(set(args.variants)) != len(args.variants):
        parser.error("Choose the primary fit and any distinct sensitivity fits")
    args.out.mkdir(parents=True, exist_ok=True)
    fitted, folds = train(args.inputs, args.cache, args.cutoff, tuple(args.variants))
    (args.out / "folds").mkdir(exist_ok=True)
    files = {f"{variant}.json": weights for variant, weights in fitted.items()}
    files.update({f"folds/{fold['fit']['fold']}.json": fold for fold in folds})
    for name, weights in files.items():
        with (args.out / name).open("x") as stream:
            json.dump(weights, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
