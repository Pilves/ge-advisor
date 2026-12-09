"""Print the study's results page from the tables ml.build wrote, and save it beside them.

    uv run --group ml python -m ml.results [--data DIR] [--draws 2000]

DIR defaults to the newest build under ~/.local/share/ge-advisor/ml/data/. The page goes to
stdout and to ~/.local/share/ge-advisor/ml/results/results-<log end, UTC>.md. Seeded: the same
tables give the same page.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ge_advisor.engine import shadow
from ml import evaluate as ev
from ml import split
from ml.build import ML_HOME, TABLES

MIN_OWN = 200  # his labelled bids before a day, before a model fitted on them alone is tried
MIN_RECAL = 50
MARKET_DRAWS = 300
MARKET_TRAIN_MAX = 200_000


def newest_build() -> Path:
    builds = sorted(
        (p for p in (ML_HOME / "data").glob("*/manifest.json")),
        key=lambda p: json.loads(p.read_text())["built_at"],
    )
    if not builds:
        raise SystemExit("no build found: run python -m ml.build <db> first")
    return builds[-1].parent


def utc(ts) -> str:
    return time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(int(ts)))


def verdict_auc(name: str, delta, n: int) -> str:
    d, (lo, hi) = delta
    size = f", n = {n}" if n else ""
    if not np.isfinite(lo):
        return f"{name}: too few to say{size}."
    span = f"ΔAUC {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{size}"
    if lo > 0:
        return f"{name} ranks fills better than the hand rule: {span}."
    if hi < 0:
        return f"{name} ranks fills worse than the hand rule: {span}."
    return f"{name}: no measurable difference from the hand rule ({span}): too small to say."


def stored_line(rows: pd.DataFrame) -> str:
    """How the scores the app stored compare with this build's (rebuilt from the same buckets)."""
    a8, f5 = rows[rows.stored_a8.notna()], rows[rows.stored_fill5.notna()]
    if not len(a8) and not len(f5):
        return "- **Stored shadow scores**: none in this copy (the app stores them from schema 29)."
    same_a8 = (a8.stored_a8 == a8.a8).mean() if len(a8) else np.nan
    same_f5 = (np.abs(f5.stored_fill5 - f5.fill5_table) < 1e-9).mean() if len(f5) else np.nan
    return (
        f"- **Stored shadow scores**: A8 on {len(a8):,} rows, the rebuild equal on {same_a8:.0%}; "
        f"fill5 on {len(f5):,} rows, equal on {same_f5:.0%} (differences: the app reads the "
        "buckets fetched by then and the engine numbers it ranked with)."
    )


def market_section(market: pd.DataFrame, draws: int) -> tuple[list[str], dict]:
    """R22 T2 on synthetic market bids: LR8 refitted per day against the thirds idea."""
    out, models = [], {}
    first = market.t.min() // split.DAY * split.DAY + split.DAY
    for label in ("fill5", "fill15"):
        d = market[market[label].notna()].reset_index(drop=True)

        def fit_lr(tr, te, label=label):
            tr = tr.sample(min(len(tr), MARKET_TRAIN_MAX), random_state=ev.SEED)
            return ev.lr8(tr, label)[0](te)

        def fit_hand(tr, te, label=label):
            return ev.pace_thirds(tr, label)(te)

        lr, folds = ev.walk_forward(d, fit_lr, time_col="t", embargo=split.EMBARGO_FILL_S,
                                    first_day=first)  # fmt: skip
        hand, _ = ev.walk_forward(d, fit_hand, time_col="t", embargo=split.EMBARGO_FILL_S,
                                  first_day=first)  # fmt: skip
        test = lr.notna()
        table = ev.compare_classifiers(
            d[label][test], {"pace thirds": hand[test], "LR8": lr[test]}, d.item_id[test],
            ref="pace thirds", draws=draws,
        )  # fmt: skip
        days = ", ".join(time.strftime("%m-%d", time.gmtime(f.day)) for f in folds)
        out += [
            f"**{label}** — {int(test.sum()):,} test bids on {d.item_id[test].nunique()} items, "
            f"test days {days}, rate {d[label][test].mean():.3f}.",
            "",
            ev.md(table),
            "",
        ]
        models[label] = table.attrs["dauc"]["LR8"]
    return out, models


def owner_section(offers: pd.DataFrame, market: pd.DataFrame | None, tables, draws: int):
    """His real bids, walk-forward by day: each test day predicted by models that saw only
    the days (and market data) whose outcomes had closed before it."""
    out, verdicts = [], {}
    for label in ("fill5", "fill15"):
        d = offers[offers[label].notna()].reset_index(drop=True)
        cols = {}

        def predict(tr, te, label=label, d=d, cols=cols):
            p = {}
            if label == "fill5":
                p["shipped thirds"] = ev.shipped_fill_record(tr)(te)
                p["R22 LR8 (committed)"] = np.array(
                    [shadow.probability(tables.fill5, r) for r in te.to_dict("records")]
                )
                if len(tr) >= MIN_RECAL:
                    trp = [shadow.probability(tables.fill5, r) for r in tr.to_dict("records")]
                    p["R22 LR8 recalibrated on his earlier days"] = ev.recalibrate(trp, tr[label])(
                        p["R22 LR8 (committed)"]
                    )
            else:
                p["his pace thirds"] = ev.pace_thirds(tr, label)(te)
            if market is not None:
                day = int(te.placed_ts.min()) // split.DAY * split.DAY
                m = market[(market.t + split.EMBARGO_FILL_S <= day) & market[label].notna()]
                m = m.sample(min(len(m), MARKET_TRAIN_MAX), random_state=ev.SEED)
                p["market LR8 refitted"] = ev.lr8(m, label)[0](te)
            if len(tr) >= MIN_OWN:
                p["LR8 fitted on his bids"] = ev.lr8(tr, label)[0](te)
            for k, v in p.items():
                cols.setdefault(k, np.full(len(d), np.nan))[te.index] = v
            return p[next(iter(p))]

        _, folds = ev.walk_forward(d, predict, time_col="placed_ts", embargo=split.EMBARGO_FILL_S)
        if not folds:
            out += [f"**{label}**: no day has an earlier day to learn from yet.", ""]
            continue
        ref = next(iter(cols))
        test = np.isfinite(cols[ref])
        preds = {k: v[test] for k, v in cols.items() if np.isfinite(v[test]).all()}
        y, items = d[label][test], d.item_id[test]
        table = ev.compare_classifiers(y, preds, items, ref=ref, draws=draws)
        train_n = [len(f.train) for f in folds]
        days = ", ".join(time.strftime("%m-%d", time.gmtime(f.day)) for f in folds)
        own = (
            ""
            if "LR8 fitted on his bids" in preds
            else f" A model fitted on his bids alone needs {MIN_OWN} labelled bids before a day "
            f"(the largest training set so far: {max(train_n)})."
        )
        out += [
            f"**{label}** — {int(test.sum())} of his bids with a known label on "
            f"{items.nunique()} items, test days {days} (training: his bids of the earlier days, "
            f"{', '.join(map(str, train_n))}; market rows up to 65 min before each day), "
            f"rate {y.mean():.3f}.{own}",
            "",
            ev.md(table),
            "",
        ]
        if label == "fill5":
            main = "R22 LR8 (committed)"
            out += [
                f"Calibration of {main} on these bids, by decile of the prediction:",
                "",
                ev.md(ev.calibration(y, preds[main]).T),
                "",
            ]
        verdicts[label] = {k: v for k, v in table.attrs["dauc"].items() if k != ref}
        verdicts[label + "_n"] = int(test.sum())
    return out, verdicts


def a8_section(offers: pd.DataFrame, draws: int) -> tuple[list[str], tuple | None, int]:
    picks = offers[(offers.link == "app") & offers.a8.notna() & offers.profit_6h.notna()]
    picks = picks.reset_index(drop=True)
    n_linked = int((offers.link == "app").sum())
    if len(picks) < 10:
        few = f"{len(picks)} linked picks with a score and a 6 h outcome: too few to say."
        return [few, ""], None, len(picks)
    table = ev.rank_correlations(
        {"live rank (rank_ep)": picks.rank_ep, "A8": picks.a8}, picks.profit_6h, picks.item_id,
        ref="live rank (rank_ep)", draws=draws,
    )  # fmt: skip
    quint = {
        name: ev.by_quantile(picks[col], picks.profit_6h).round(0).astype(int)
        for name, col in (("A8", "a8"), ("live rank (rank_ep)", "rank_ep"))
    }
    rules = picks.quote_rule.value_counts().to_dict()
    out = [
        f"{len(picks)} of his {n_linked} linked picks have an A8 score and a 6 h outcome "
        f"({picks.item_id.nunique()} items, placed {utc(picks.placed_ts.min())} .. "
        f"{utc(picks.placed_ts.max())}). A8 is R22's table as committed: fitted on market data "
        "through 2026-11-17 17:55Z (labels to 23:55Z), so every pick here is out of its sample. "
        f"Scored at the quote each row showed ({rules}). Realised = round trip after tax 6 h "
        "after placing, unsold units marked at the instant-sell price; an unfilled pick counts 0.",
        "",
        ev.md(table),
        "",
        "Mean realised gp per pick by quintile of each score (1 = lowest):",
        "",
    ]
    for name, q in quint.items():
        q.index.name = name
        out += [ev.md(q.T), ""]
    return out, table.attrs["delta"]["A8"], len(picks)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, help="a build folder (default: the newest)")
    ap.add_argument("--draws", type=int, default=ev.DRAWS, help="item resamples per interval")
    args = ap.parse_args(argv)
    data = args.data or newest_build()
    manifest = json.loads((data / "manifest.json").read_text())
    offers = pd.read_parquet(data / "offers.parquet")
    rows = pd.read_parquet(data / "rows.parquet")
    market = (
        pd.read_parquet(data / "market.parquet") if (data / "market.parquet").exists() else None
    )
    tables = shadow.Tables(
        shadow.parse_points(json.loads((TABLES / "ranker_points_a8.json").read_text())),
        shadow.parse_logistic(json.loads((TABLES / "fill5_lr8.json").read_text())),
    )
    linked = offers[offers.link == "app"]
    shown = rows[rows.logged_in & (rows["mode"] == "flip_now")]
    lines = [
        f"# ge-advisor model study: results to {utc(manifest['as_of'])}",
        "",
        f"Database `{Path(manifest['db']).name}` (schema {manifest['schema']}), built "
        f"{utc(manifest['built_at'])} at {manifest['git']}; tables {manifest['tables']}; "
        f"intervals: 95%, {args.draws:,} resamples of items (market: {MARKET_DRAWS}).",
        "",
        "## Data",
        "",
        f"- **Buys**: {len(offers)} placed {utc(offers.placed_ts.min())} .. "
        f"{utc(offers.placed_ts.max())} on {offers.item_id.nunique()} items; linked to a shown "
        f"row {len(linked)}, not shown {int((offers.link == 'none').sum())}, before the "
        f"exposure record {int((offers.link == 'unknown').sum())}.",
        "- **Outcomes known**: "
        + ", ".join(
            f"{c} {int(offers[c].notna().sum())} ({int(linked[c].notna().sum())} linked)"
            for c in ("fill5", "fill15", "fill60", "share_60", "profit_6h", "kept_share")
        )
        + f". Clocks stop at: {offers.stop_reason.value_counts().to_dict()}.",
        f"- **Shown rows**: {len(rows):,} recorded {utc(rows.created_ts.min())} .. "
        f"{utc(rows.created_ts.max())}; Buy now rows shown while he was logged in: "
        f"{len(shown):,}, of which he took {int(shown.taken.sum())}.",
        f"- **Market bids** (synthetic, R22 T2): {0 if market is None else len(market):,}.",
        stored_line(rows),
        "",
        "## Fill within 5 / 15 min (R22 T2)",
        "",
        "Hand rule: the pace thirds the app ships (fill_record; for 15 min, the same thirds "
        "fitted at 15 min). Labels: 1 if the first fill came by then, 0 if the bid was watched "
        "that long without one, unknown (dropped) if its clock stopped first: he cancels slow "
        "bids, so the known labels lean fast (R22 §5).",
        "",
        "### His bids, walk-forward by day",
        "",
    ]
    own, own_v = owner_section(offers, market, tables, args.draws)
    lines += own
    market_v = {}
    if market is not None:
        lines += ["### Synthetic market bids, walk-forward by day (65 min embargo)", ""]
        m, market_v = market_section(market, MARKET_DRAWS)
        lines += m
    lines += ["## Pick quality: A8 on his linked picks", ""]
    a8_lines, a8_delta, a8_n = a8_section(offers, args.draws)
    lines += a8_lines
    lines += ["## Verdicts", ""]
    for label in ("fill5", "fill15"):
        for name, delta in own_v.get(label, {}).items():
            lines.append(
                "- " + verdict_auc(f"{label}, his bids, {name}", delta, own_v[label + "_n"])
            )
        if label in market_v:
            lines.append("- " + verdict_auc(f"{label}, market bids, LR8", market_v[label], 0))
    if a8_delta is None:
        lines.append(f"- Pick quality: {a8_n} scored picks with an outcome: too small to say.")
    else:
        d, (lo, hi) = a8_delta
        if np.isfinite(lo) and (lo > 0 or hi < 0):
            better = "better" if lo > 0 else "worse"
            lines.append(
                f"- Pick quality: A8 orders his picks' realised profit {better} than the live "
                f"rank: ΔSpearman {d:+.3f} [{lo:+.3f}, {hi:+.3f}], n = {a8_n}."
            )
        else:
            lines.append(
                f"- Pick quality: no measurable difference between A8 and the live rank "
                f"(ΔSpearman {d:+.3f} [{lo:+.3f}, {hi:+.3f}], n = {a8_n}): too small to say."
            )
    lines += [
        "- Nothing here changes a pick: the app only stores these scores (Calibration → Shadow "
        "models).",
        "",
    ]
    page = "\n".join(lines)
    print(page)
    out = ML_HOME / "results"
    out.mkdir(parents=True, exist_ok=True)
    name = time.strftime("results-%Y%m%d-%H%MZ.md", time.gmtime(manifest["as_of"]))
    (out / name).write_text(page)
    print(f"\n(saved to {out / name})")


if __name__ == "__main__":
    main()
