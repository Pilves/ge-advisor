"""Prospective two-week paper trial. Seal forecasts before prices in their window can trade."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd

from ml.selloff import forecast
from ml.selloff_data import FEATURES, HORIZON_S, features_at, make_frame, outcomes_at

DAY = 86400
CONTAINER = "osrs-flipper-ge-advisor-1"
# Only a short public-market projection is published. Forecast history stays on the ML host.
PUBLISH = """
import os, sys, tempfile
from pathlib import Path
dst = Path(os.environ['GE_DB_PATH']).parent / 'selloff-outlook.json'
with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
    tmp = Path(f.name)
    try:
        f.write(sys.stdin.buffer.read())
        f.flush()
        os.fsync(f.fileno())
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)
"""


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def encode(value):
    return (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()


def seal(path, record, *, deadline=None, clock=time.time):
    """Publish complete files once, with a final deadline check after writing."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(encode(record))
            f.flush()
            os.fsync(f.fileno())
            if deadline is not None and clock() >= deadline:
                raise TimeoutError("Forecast window already started; discard this late prediction")
            os.link(tmp, path)
            directory_fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            tmp.unlink(missing_ok=True)


def prepare(market, root, revision):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    frame_path = root / "training.parquet"
    if frame_path.exists() or (root / "trial.json").exists():
        raise FileExistsError("A frozen training frame already exists")
    from ml.snapshots import open_snapshot

    with open_snapshot(market, market_only=True) as conn:
        cutoff = conn.execute(
            "SELECT max(fetched_at) FROM fetch_log WHERE endpoint='5m' AND http_status=200"
        ).fetchone()[0]
    frame = make_frame(market)
    if frame.empty or cutoff is None or cutoff > time.time():
        raise ValueError("Need a historical snapshot with available training decisions")
    start = (int(time.time()) // HORIZON_S + 1) * HORIZON_S
    with frame_path.open("xb") as stream:
        frame.to_parquet(stream, index=False)
    seal(
        root / "trial.json",
        {
            "revision": revision,
            "snapshot_sha256": digest(market),
            "frame_sha256": digest(frame_path),
            "cutoff": int(cutoff) // HORIZON_S * HORIZON_S,
            "start": start,
            "end": start + 14 * DAY,
        },
    )


def checkpoint(path, ts, *, execution_inputs=False):
    script = Path(__file__).with_name("selloff_slice.py").read_bytes()
    args = [str(ts), "--execution-inputs"] if execution_inputs else [str(ts)]
    with path.open("xb") as target:
        subprocess.run(
            ["docker", "exec", "-i", CONTAINER, "/app/.venv/bin/python", "-", *args],
            input=script,
            stdout=target,
            check=True,
            timeout=45,
        )


def score(training, candidates, ts, spec):
    from ml.selloff_onset import onset_forecasts

    # Keep the price model on exactly the training and validation dates from its evaluation.
    prior_dates = training[training.ts < spec["cutoff"] // DAY * DAY]
    result = forecast(prior_dates, FEATURES, candidates, ts, limit=len(candidates))
    onset = onset_forecasts(training, candidates, spec["cutoff"])
    early = {} if onset is None else onset.set_index("item_id").to_dict("index")
    for row in result["rows"]:
        extra = early.get(row["item_id"])
        if extra is not None:
            row.update(
                onset_probability=float(extra["onset_probability"]),
                onset_item_baseline=float(extra["onset_item_baseline"]),
                onset_watch=bool(extra["onset_watch"]),
                onset_baseline_watch=bool(extra["onset_baseline_watch"]),
            )
    return result


def projection(record):
    watches = [row for row in record["rows"] if row.get("onset_watch")]
    if len(watches) > 1:
        raise ValueError("Only one early paper watch is allowed per half-hour")
    fields = (
        "item_id",
        "reference_gp",
        "low_p50_gp",
        "low_p10_gp",
        "onset_probability",
        "onset_item_baseline",
    )
    watch = {key: watches[0][key] for key in fields} if watches else None
    return dict(record, rows=record["rows"][:10], early_watch=watch)


def publish(record):
    public = projection(record)
    subprocess.run(
        ["docker", "exec", "-i", CONTAINER, "/app/.venv/bin/python", "-c", PUBLISH],
        input=encode(public),
        check=True,
        timeout=20,
    )


def grade(market, record):
    cols = ["item_id", "reference_gp"]
    candidates = pd.DataFrame(record["rows"], columns=cols)
    if candidates.empty:
        return []
    labels = outcomes_at(market, record["as_of"], candidates)
    # Convert missing observations to JSON null; these never count as misses.
    return json.loads(labels.to_json(orient="records", double_precision=15))


def capture(root):
    spec = json.loads((root / "trial.json").read_bytes())
    now = time.time()
    ts = (int(now) // HORIZON_S + 1) * HORIZON_S
    if ts < spec["start"] or ts - now > 300:
        raise ValueError("Run in the last five minutes before a trial half-hour")
    record_path = root / "forecasts" / f"{ts}.json"
    with tempfile.TemporaryDirectory(dir=root) as d:
        market = Path(d) / "market.db"
        checkpoint(market, ts)
        if ts < spec["end"]:
            if record_path.exists():
                record = json.loads(record_path.read_bytes())
            else:
                frame_path = root / "training.parquet"
                if digest(frame_path) != spec["frame_sha256"]:
                    raise ValueError("Frozen training frame changed")
                rows = features_at(market, ts)
                record = score(pd.read_parquet(frame_path), rows, ts, spec)
                record.update(issued_at=int(time.time()), revision=spec["revision"])
                seal(record_path, record, deadline=ts)
            publish(record)
            print(f"Sealed {len(record['rows'])} item forecasts for {ts}")
        # Resolve recent sealed forecasts after at least two full hours. The independent review
        # command also accepts a later complete archive, including after an extended outage.
        for path in sorted((root / "forecasts").glob("*.json")):
            clock = int(path.stem)
            out = root / "outcomes" / path.name
            if 2 * 3600 <= ts - clock <= 7 * 3600 and not out.exists():
                observed = grade(market, json.loads(path.read_bytes()))
                seal(out, {"as_of": clock, "rows": observed})
        if ts >= spec["end"] + 2 * 3600:
            (root / "finished").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("prepare", help="Freeze a checkpointed market training set once")
    init.add_argument("market", type=Path)
    init.add_argument("directory", type=Path)
    init.add_argument("--revision", required=True)
    run = sub.add_parser("capture", help="Seal and publish from the existing ingester on must")
    run.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.market, args.directory, args.revision)
    else:
        capture(args.directory)


if __name__ == "__main__":
    main()
