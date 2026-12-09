"""Build the registered October 11 funded-slate training or scoring inputs."""

import argparse
import json
import os
import sqlite3
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from ml import october_wallet_source as source

PROTOCOL = Path(__file__).resolve().parents[1] / "research/r35/funded-slate-protocol.md"
PROTOCOL_SHA = "14fb36afbe9254f24318f18be00a2ba7a7846958d00c61b5b2ca77b1457fb9d0"
PHASE = "funded-slate-development"
BOUNDS = source.Bounds(source.date(7, 8), source.date(11), source.date(15, 0, 30))
AREA = source.AREA / "slate-funding"


def build(phase, area):
    return source.materialize(
        phase,
        area / phase,
        BOUNDS,
        source.Sources.approved(),
        train_dir=area / "train" if phase == "score" else None,
        protocol=(PROTOCOL, PROTOCOL_SHA),
    )


def checked_warm(menus, labels):
    """Fit only the original response, then compare portable and sklearn scores on every row."""
    import numpy as np
    from threadpoolctl import threadpool_limits

    from ml import october_wallet_fit as common

    cutoff = BOUNDS.cutoff
    dates = {common.replay.utc_date(t) for t in menus}
    total = sum(map(len, menus.values()))
    if len(dates) != 4 or len(menus) < 12 or total < 500:
        raise ValueError(
            f"Insufficient warm support: {len(dates)} dates, {len(menus)} menus, {total} tickets"
        )
    for t, rows in menus.items():
        if (
            not BOUNDS.first_menu <= t <= BOUNDS.fit_day - 5 * common.HOUR
            or t % common.HOUR
            or len(labels[t]) != len(rows)
            or not rows
        ):
            raise ValueError("Invalid training clock or incomplete label set")
        if any(not t < o["label_available_at"] < cutoff for o in labels[t]):
            raise ValueError("Warm training label outside time bounds")
    vectors = [common.features(r) for _, menu in sorted(menus.items()) for r in menu]
    with threadpool_limits(limits=1):
        model, audit = common.learning.fit(
            common.FittingTape(labels, cutoff, False), menus, BOUNDS.fit_day
        )
        if model is None or (audit["tickets"], audit["menus"], audit["training_dates"]) != (
            total,
            len(menus),
            sorted(dates),
        ):
            raise ValueError("Original fitter did not consume all registered menus")
        data = common.data_bytes(common.encode(model))
        exported = common.Ranker(json.loads(data), {}).predict(vectors)
        if not np.array_equal(exported, model.predict(vectors)):
            raise ValueError("Portable warm predictions differ on original training rows")
    return data, {
        "training": audit,
        "score_parity": {"rows": total, "maximum_absolute_error": 0.0},
        "hyperparameters": model.get_params(),
    }


def fit(train_dir, output):
    from ml import october_wallet_fit as common

    if source.digest(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("Funded-slate protocol identity changed")
    approved = source.Sources.approved()
    m = source.read_published(
        train_dir,
        {
            "version": source.SOURCE_VERSION,
            "phase": "train",
            "timing": "modeled",
            "protocol_sha256": PROTOCOL_SHA,
            "first_train_issue": BOUNDS.first_menu,
            "fit_day": BOUNDS.fit_day,
            "cutoff_exclusive": BOUNDS.cutoff,
            "last_train_issue": BOUNDS.fit_day - 5 * common.HOUR,
            "score_end_with_closing": BOUNDS.score_end,
            "latest_rows": 0,
            "hourly_source_sha256": approved.hourly_sha,
            "static_source_sha256": approved.static_sha,
            "model_epoch": source.archive.FIRST,
            "modeled_training_lags": source.TRAIN_LAG,
        },
    )
    market = train_dir / "market.db"
    common.check_market(market, BOUNDS.cutoff)
    if (
        common.hash_bytes(common.data_bytes(asdict(common.settings.load_params("session"))))
        != common.SESSION_PARAMS_SHA
    ):
        raise ValueError("Original session parameters differ")
    clocks, known, scheduled = common.clock_support(market, BOUNDS.first_menu, BOUNDS.fit_day)
    begin = monotonic()
    with tempfile.TemporaryDirectory(prefix=".fit-planner-", dir=output.parent) as scratch:
        menus, statuses = common.screen(market, Path(scratch), clocks)
    print(f"Native planner returned {len(menus)} nonempty menus", flush=True)
    labels, label_audit = common.label_menus(market, menus, known, BOUNDS.cutoff)
    for t, queue, label in label_audit["per_menu_issue_queue_and_label_receipts"]:
        if not queue < t < label < BOUNDS.cutoff:
            raise ValueError("Queue/issue/label receipt order changed")
    weights, warm = checked_warm(menus, labels)
    rates, freq = common.frequency(market, BOUNDS.fit_day)
    assets = {"warm.json": weights, "frequency.json": rates}
    report = {
        "phase": PHASE,
        "day": BOUNDS.fit_day,
        "cutoff": BOUNDS.cutoff,
        "first_issue": BOUNDS.first_menu,
        "last_possible_issue": BOUNDS.fit_day - 5 * common.HOUR,
        "protocol_sha256": PROTOCOL_SHA,
        "train_market_sha256": m["market_sha256"],
        "train_manifest_sha256": source.digest(train_dir / "manifest.json"),
        "catalogue_sha256": m["catalogue_sha256"],
        "real_receipts_sha256": m["receipt_bytes_sha256"],
        "publication_lag": source.TRAIN_LAG,
        "scheduled_clocks": scheduled,
        "complete_queue_and_outcome_clocks": len(clocks),
        "screen_status": statuses,
        "session_params_sha256": common.SESSION_PARAMS_SHA,
        "fits": {"warm": warm},
        "labels": {
            k: label_audit[k]
            for k in ("per_menu_issue_queue_and_label_receipts", "ordered_training_rows_sha256")
        },
        "frequency": freq,
        "stage_seconds": {"planner_labels_and_fits": round(monotonic() - begin, 3)},
        "sha256": {k: common.hash_bytes(v) for k, v in assets.items()},
    }
    return common.publish(output, {**assets, "manifest.json": common.data_bytes(report)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "fit", "score"))
    args = parser.parse_args(argv)
    AREA.mkdir(exist_ok=True, parents=True)
    os.environ["SQLITE_TMPDIR"] = str(AREA)
    try:
        report = (
            fit(AREA / "train", AREA / "fit") if args.phase == "fit" else build(args.phase, AREA)
        )
    except source.IncompleteSource as exc:
        parser.exit(75, str(exc) + "\n")
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", 0) & 255 in (
            sqlite3.SQLITE_LOCKED,
            sqlite3.SQLITE_BUSY,
        ):
            parser.exit(75, str(exc) + "\n")
        raise
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
