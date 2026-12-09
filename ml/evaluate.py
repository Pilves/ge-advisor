"""The evaluation every model in ml/ goes through: walk-forward predictions by day (ml/split.py),
AUC / Brier / rank correlation with intervals from resampling items, calibration by decile, and
markdown tables. Seeded, so a rerun on the same tables prints the same numbers.

Resampling items, not rows: one item's offers move together (R22 T2), so treating them as
independent would make the intervals too narrow.
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ge_advisor import fill_record
from ml import split

SEED = 28
DRAWS = 2000

# R22 T2's sixteen continuous candidates for the fill LR8 (t2_model.CONT)
FILL_TERMS = [
    "pos_new_bp", "pos_med_bp", "log_touch", "log_cross", "q_rel", "liq", "log_bid", "ofi12",
    "ofi3", "sig5", "since_low", "nbuck_low12", "persist12", "dev6h", "dev24h", "trend24_7d",
]  # fmt: skip


def auc(y, p) -> float:
    y = np.asarray(y, float)
    return float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else np.nan


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def spearman(x, y) -> float:
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def resample_items(items, draws: int = DRAWS, seed: int = SEED):
    """Row positions of `draws` resamples: whole items drawn with replacement."""
    rng = np.random.default_rng(seed)
    items = np.asarray(items)
    uniq = np.unique(items)
    by = {u: np.flatnonzero(items == u) for u in uniq}
    for _ in range(draws):
        yield np.concatenate([by[u] for u in rng.choice(uniq, len(uniq), replace=True)])


def interval(draws) -> tuple[float, float]:
    d = np.asarray([x for x in draws if np.isfinite(x)])
    return (np.nan, np.nan) if len(d) < 10 else tuple(np.quantile(d, [0.025, 0.975]))


def fmt(value: float, ci=None, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "–"
    s = f"{value:+.{digits}f}" if ci is not None and ci != "abs" else f"{value:.{digits}f}"
    if ci is not None and ci != "abs" and np.isfinite(ci[0]):
        s += f" [{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"
    return s


def compare_classifiers(
    y, preds: Mapping[str, np.ndarray], items, ref: str, draws: int = DRAWS
) -> pd.DataFrame:
    """Per model: AUC and Brier with 95% item-resample intervals, and their paired differences
    from `ref` (the hand rule) over the same resamples."""
    y = np.asarray(y, float)
    names = list(preds)
    p = {k: np.clip(np.asarray(v, float), 1e-6, 1 - 1e-6) for k, v in preds.items()}
    boot = {k: {"auc": [], "brier": [], "dauc": [], "dbrier": []} for k in names}
    for ii in resample_items(items, draws):
        yb = y[ii]
        if not 0 < yb.mean() < 1:
            continue
        a_ref, b_ref = auc(yb, p[ref][ii]), brier(yb, p[ref][ii])
        for k in names:
            a, b = auc(yb, p[k][ii]), brier(yb, p[k][ii])
            boot[k]["auc"].append(a)
            boot[k]["brier"].append(b)
            boot[k]["dauc"].append(a - a_ref)
            boot[k]["dbrier"].append(b - b_ref)
    rows = {}
    a_ref, b_ref = auc(y, p[ref]), brier(y, p[ref])
    for k in names:
        a, b = auc(y, p[k]), brier(y, p[k])
        lo, hi = interval(boot[k]["auc"])
        rows[k] = {
            "AUC": f"{a:.3f} [{lo:.3f}, {hi:.3f}]",
            "Brier": f"{b:.3f}",
            f"ΔAUC vs {ref}": "" if k == ref else fmt(a - a_ref, interval(boot[k]["dauc"])),
            f"ΔBrier vs {ref}": "" if k == ref else fmt(b - b_ref, interval(boot[k]["dbrier"])),
            "mean p": f"{p[k].mean():.3f}",
        }
    out = pd.DataFrame(rows).T
    out.attrs["dauc"] = {k: (auc(y, p[k]) - a_ref, interval(boot[k]["dauc"])) for k in names}
    return out


def calibration(y, p, bins: int = 10) -> pd.DataFrame:
    """Observed rate against the mean prediction, by decile of the prediction."""
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    d["bin"] = pd.qcut(d.p.rank(method="first"), min(bins, len(d)), labels=False) + 1
    g = d.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
    return g.round(3)


def walk_forward(
    df: pd.DataFrame,
    fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    *,
    time_col: str,
    embargo: int,
    min_train: int = 1,
    first_day: int | None = None,
) -> tuple[pd.Series, list[split.Fold]]:
    """Out-of-fold predictions: each UTC day predicted by `fit_predict(train, test)` fitted on
    the rows whose outcome window closed before that day began. Days without a fold stay NaN."""
    folds = split.folds(
        df[time_col].tolist(), embargo=embargo, min_train=min_train, first_day=first_day
    )
    pred = np.full(len(df), np.nan)
    for f in folds:
        pred[list(f.test)] = fit_predict(df.iloc[list(f.train)], df.iloc[list(f.test)])
    return pd.Series(pred, index=df.index), folds


# --- the models carried over from R22 -------------------------------------------------------


def lr8(train: pd.DataFrame, label: str, terms=FILL_TERMS) -> tuple[Callable, dict]:
    """R22 T2's LR8, fitted on `train` only: standardise (clip 4 sd, missing = mean), an L1
    logistic (C 0.01) picks the 8 largest terms, a plain logistic refits them. Returns the
    predictor and the fit as a table in ml/tables/fill5_lr8.json's format."""
    y = train[label].to_numpy(float)
    x = train[terms].astype(float)
    mu, sd = x.mean(), x.std().replace(0, 1).fillna(1)

    def z(d):
        return ((d[terms].astype(float) - mu) / sd).clip(-4, 4).fillna(0).to_numpy()

    zt = z(train)
    l1 = LogisticRegression(l1_ratio=1.0, C=0.01, solver="liblinear", max_iter=3000).fit(zt, y)
    top = np.argsort(-np.abs(l1.coef_[0]))[:8]
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(zt[:, top], y)
    table = {
        "intercept": float(lr.intercept_[0]),
        "terms": [
            {
                "feature": terms[i],
                "mean": float(mu.iloc[i]),
                "sd": float(sd.iloc[i]),
                "coef": float(c),
            }  # fmt: skip
            for i, c in zip(top, lr.coef_[0], strict=True)
        ],
    }
    return (lambda d: lr.predict_proba(z(d)[:, top])[:, 1]), table


def recalibrate(train_p, train_y) -> Callable:
    """A logistic on the logit of a fixed model's prediction: fixes its level and slope."""

    def logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    m = LogisticRegression(C=1e6).fit(logit(train_p), np.asarray(train_y, float))
    return lambda p: m.predict_proba(logit(p))[:, 1]


def pace_thirds(train: pd.DataFrame, label: str) -> Callable:
    """The thirds idea on market rows (R22's 'hand'): thirds of the touch curve's pace (the
    shipped fill_record.pace_h), each third's training rate."""
    pace = train.pace_h.replace(np.inf, np.nan)
    cuts = np.nanquantile(pace, [1 / 3, 2 / 3])
    y = train[label].to_numpy(float)
    b = np.digitize(pace.fillna(np.inf), cuts)
    rates = pd.Series(y).groupby(b).mean().reindex(range(3)).fillna(y.mean()).to_numpy()
    return lambda d: rates[np.digitize(d.pace_h.replace(np.inf, np.nan).fillna(np.inf), cuts)]


def shipped_fill_record(train: pd.DataFrame) -> Callable:
    """The app's own rule (fill_record.summary + leg), fitted on `train` offers: the Kaplan-Meier
    chance of a first fill within 5 min of the pace third an offer falls in, the clock stopping
    as the app stops it. Too few offers for any figure: the training base rate."""
    offers = [
        fill_record.Offer(
            "buy",
            int(r.placed_ts),
            None if pd.isna(r.first_fill_ts) else int(r.first_fill_ts),
            int(r.stop_ts),
            float(r.pace_h),
            bool(r.dip),
        )
        for r in train.itertuples()
    ]
    record = fill_record.summary(offers)
    base = float(train.fill5.mean())

    def predict(d):
        out = []
        for pace in d.pace_h:
            leg = fill_record.leg(record, "buy", float(pace))
            out.append(base if leg is None else leg["p"])
        return np.array(out)

    return predict


def by_quantile(score, outcome, q: int = 5) -> pd.DataFrame:
    """Mean outcome by quantile of a score (lowest first)."""
    d = pd.DataFrame({"score": np.asarray(score, float), "outcome": np.asarray(outcome, float)})
    d["q"] = pd.qcut(d.score.rank(method="first"), q, labels=False) + 1
    return d.groupby("q").agg(
        n=("outcome", "size"), score=("score", "mean"), realised=("outcome", "mean")
    )


def rank_correlations(
    scores: Mapping[str, np.ndarray], outcome, items, ref: str, draws: int = DRAWS
) -> pd.DataFrame:
    """Spearman correlation of each score with the outcome, with item-resample intervals, and the
    paired difference from `ref`."""
    y = np.asarray(outcome, float)
    s = {k: np.asarray(v, float) for k, v in scores.items()}
    boot = {k: ([], []) for k in s}
    for ii in resample_items(items, draws):
        r_ref = spearman(s[ref][ii], y[ii])
        for k in s:
            r = spearman(s[k][ii], y[ii])
            boot[k][0].append(r)
            boot[k][1].append(r - r_ref)
    rows = {}
    r_ref = spearman(s[ref], y)
    for k in s:
        r = spearman(s[k], y)
        lo, hi = interval(boot[k][0])
        rows[k] = {
            "Spearman": f"{r:+.3f} [{lo:+.3f}, {hi:+.3f}]",
            f"Δ vs {ref}": "" if k == ref else fmt(r - r_ref, interval(boot[k][1])),
        }
    out = pd.DataFrame(rows).T
    out.attrs["delta"] = {k: (spearman(s[k], y) - r_ref, interval(boot[k][1])) for k in s}
    return out


def md(df: pd.DataFrame) -> str:
    """A DataFrame as a markdown table (no tabulate dependency)."""
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [
            f"{v:,.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v) for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
