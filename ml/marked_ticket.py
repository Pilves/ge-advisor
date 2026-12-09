"""Fit and grade the offline two-part marked-return ranker on native ticket panels."""

import argparse
import json
from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ge_advisor.config import Config
from ml.native_menu_learning import fit_warm_regressor
from ml.ranker_refit_build import encode, write_json
from ml.selloff_trial import digest

DAY = 86400
FEATURES = (
    *(f"f{i}" for i in range(10)),
    *(
        f"ret_{side}_{span}"
        for side in ("low", "high")
        for span in ("15m", "1h", "4h", "24h", "7d")
    ),
    "pos_24h",
    "pos_7d",
    "bid_low24",
    "ask_high24",
    "bid_last_low",
    "ask_last_high",
    "vol_5m",
    "vol_24h",
    "vol_7d",
    "fall_run_5m",
    "fall_run_1h",
    "spread_now",
    "spread_vs_med",
    "flow_1h_24h",
    "flow_24h_7d",
    "sell_share_1h",
    "sell_share_24h",
)
COLUMNS = ["ts", "rank", "item_id", "menu_n", "ok_half", "g_half", "t_half", *FEATURES]
SCHEMA = "marked-ticket-hurdle-v1"


def midnight(value):
    return int(datetime.combine(date.fromisoformat(value), time.min, tzinfo=UTC).timestamp())


def daily_panels(directory, start, stop):
    """Every requested UTC date needs an explicit panel, which may contain zero rows."""
    for day in range(start, stop, DAY):
        name = datetime.fromtimestamp(day, UTC).date().isoformat()
        path = directory / f"{name}.parquet"
        frame = pd.read_parquet(path, columns=COLUMNS)
        if not frame.ts.between(day, day + DAY, inclusive="left").all():
            raise ValueError(f"{path.name} contains a ticket from a different day")
        yield path, frame


def training_inputs(history, history_stop, daily, daily_stop, cutoff):
    """The daily reconstructions replace the original archive from history_stop onward."""
    if daily_stop < history_stop:
        raise ValueError("The daily archive ends before its start")
    end = min(cutoff - DAY, history_stop)
    frames = [pd.read_parquet(history, columns=COLUMNS, filters=[("ts", "<", end)])]
    sources = {history.name: digest(history)}
    for path, frame in daily_panels(daily, history_stop, min(daily_stop, cutoff - DAY)):
        sources[path.name] = digest(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), sources


def feature_matrix(frame):
    values = frame.loc[:, list(FEATURES)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(
            "Expected finite issue-time features, including archived missing sentinels"
        )
    return values


def item_ids(frame):
    ids = frame.item_id.to_numpy(dtype=float)
    if not (np.isfinite(ids) & (ids > 0) & (ids == np.floor(ids))).all():
        raise ValueError("Expected positive integer item IDs")
    return frame.item_id.astype("int64")


def fit(frame, cutoff):
    if cutoff % DAY:
        raise ValueError("Expected a UTC midnight fit cutoff")
    if not frame.ts.mod(1800).eq(30).all():
        raise ValueError("Expected half-hour issue clocks at a 30-second offset")
    prior = frame.loc[(frame.ts >= Config().model_epoch) & (frame.ts + DAY < cutoff)]
    if not prior.ok_half.isin([True, False]).all():
        raise ValueError("Missing or invalid label support flag")
    rows = prior.loc[prior.groupby("ts").ok_half.transform("all")].sort_values(["ts", "rank"])
    if rows.empty or rows.duplicated(["ts", "item_id"]).any():
        raise ValueError("Expected nonempty, unique training tickets")
    groups = rows.groupby("ts")
    if not (
        (groups.cumcount() + 1 == rows["rank"]) & (groups["rank"].transform("size") == rows.menu_n)
    ).all():
        raise ValueError("Expected complete training menus in native rank order")
    x = feature_matrix(rows)
    gain = rows.g_half.to_numpy(dtype=float)
    hours = rows.t_half.to_numpy(dtype=float)
    if not np.isfinite(gain).all() or not (np.isfinite(hours) & (hours > 0) & (hours <= 24)).all():
        raise ValueError("Expected supported marked GP and positive hours within the label window")
    weight = hours / rows.menu_n.to_numpy()
    rate = gain / hours
    active = gain != 0
    if active.all() or not active.any():
        raise ValueError("Both zero and nonzero outcomes are needed for the two-part fit")

    direct = fit_warm_regressor(x, rate, weight)
    conditional = fit_warm_regressor(x[active], rate[active], weight[active])
    # Match the direct control's tree settings, changing only the objective.
    settings = (
        "max_iter",
        "learning_rate",
        "max_leaf_nodes",
        "min_samples_leaf",
        "early_stopping",
        "random_state",
    )
    classifier = HistGradientBoostingClassifier(**{k: getattr(direct, k) for k in settings})
    with threadpool_limits(limits=1):
        classifier.fit(x, active, sample_weight=weight)
    prior_win = float((gain > 0).mean())
    counts = rows.assign(win=gain > 0).groupby(item_ids(rows)).win.agg(["sum", "count"])
    frequency = (counts["sum"] + 20 * prior_win) / (counts["count"] + 20)
    heads = {
        "nonzero": encode(classifier),
        "conditional_rate": encode(conditional),
        "direct": encode(direct),
    }
    sample = x[:: max(1, len(x) // 1024)]
    with threadpool_limits(limits=1):
        for key, expected in (
            ("nonzero", classifier.decision_function(sample)),
            ("conditional_rate", conditional.predict(sample)),
            ("direct", direct.predict(sample)),
        ):
            np.testing.assert_array_equal(raw_score(heads[key], sample), expected)
    return {
        "schema": SCHEMA,
        "features": list(FEATURES),
        "heads": heads,
        "frequency": {str(int(k)): float(v) for k, v in frequency.items()},
        "unseen_frequency": prior_win,
        "fit": {
            "cutoff": cutoff,
            "first_issue": int(rows.ts.min()),
            "last_issue": int(rows.ts.max()),
            "menus": groups.ngroups,
            "tickets": len(rows),
            "nonzero": int(active.sum()),
            "negative": int((gain < 0).sum()),
            "parity_rows": len(sample),
        },
    }


def raw_score(head, x):
    """Evaluate the archived base-plus-trees format on a matrix, in export order."""
    scores = np.full(len(x), head["base"], dtype=float)
    for tree in head["trees"]:
        pending = [(0, np.arange(len(x)))]
        while pending:
            index, rows = pending.pop()
            node = tree[index]
            if len(node) == 1:
                scores[rows] += node[0]
                continue
            feature, threshold, left, right = node
            if not (
                0 <= feature < x.shape[1] and index < left < len(tree) and index < right < len(tree)
            ):
                raise ValueError("Invalid exported split")
            match = x[rows, feature] <= threshold
            if match.any():
                pending.append((left, rows[match]))
            if not match.all():
                pending.append((right, rows[~match]))
    return scores


def score(model, frame):
    if model["schema"] != SCHEMA or model["features"] != list(FEATURES):
        raise ValueError("Unexpected marked-ticket feature schema")
    if not frame.ts.ge(model["fit"]["cutoff"]).all():
        raise ValueError("Cannot grade a ticket before the historical fit cutoff")
    x = feature_matrix(frame)
    heads = model["heads"]
    frequency = item_ids(frame).map({int(k): p for k, p in model["frequency"].items()})
    return frame.assign(
        hurdle=expit(raw_score(heads["nonzero"], x)) * raw_score(heads["conditional_rate"], x),
        direct=raw_score(heads["direct"], x),
        frequency=frequency.fillna(model["unseen_frequency"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--history", required=True, type=Path)
    train.add_argument("--history-stop", required=True, type=midnight)
    train.add_argument("--daily", required=True, type=Path)
    train.add_argument(
        "--daily-stop",
        required=True,
        type=midnight,
        help="exclusive UTC end of the available daily training archive",
    )
    train.add_argument("--cutoff", required=True, type=midnight)
    train.add_argument("--out", required=True, type=Path)
    predict = commands.add_parser("score", help="print scores for issue-time tickets as CSV")
    predict.add_argument("--model", required=True, type=Path)
    predict.add_argument("--tickets", required=True, type=Path)
    grade = commands.add_parser("grade")
    grade.add_argument("--model", required=True, type=Path)
    grade.add_argument("--daily", required=True, type=Path)
    grade.add_argument("--start", required=True, type=midnight)
    grade.add_argument("--stop", required=True, type=midnight)
    grade.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "score":
        columns = ["ts", "rank", "item_id"]
        frame = pd.read_parquet(args.tickets, columns=[*columns, *FEATURES])
        scored = score(json.loads(args.model.read_bytes()), frame)
        print(scored[[*columns, "hurdle", "direct", "frequency"]].to_csv(index=False), end="")
        return
    if args.out.suffix.lower() != ".json":
        parser.error("--out must be a JSON file")
    if args.command == "fit":
        if args.out.resolve() == args.history.resolve():
            parser.error("--out would replace the training archive")
        frame, inputs = training_inputs(
            args.history, args.history_stop, args.daily, args.daily_stop, args.cutoff
        )
        result = fit(frame, args.cutoff)
        result["sources"] = inputs
    else:
        from ml.marked_ticket_evaluation import evaluate

        if args.out.resolve() == args.model.resolve():
            parser.error("--out would replace the fitted model")
        model = json.loads(args.model.read_bytes())
        if args.stop <= args.start:
            parser.error("--stop must follow --start")
        if args.start < model["fit"]["cutoff"]:
            parser.error("The evaluation period must follow the training cutoff")
        frames, inputs = [], {}
        for path, frame in daily_panels(args.daily, args.start, args.stop):
            frames.append(frame)
            inputs[path.name] = digest(path)
        result = evaluate(score(model, pd.concat(frames, ignore_index=True)), args.start, args.stop)
        result.update(model_sha256=digest(args.model), sources=inputs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
