"""Count hourly forecast and training windows supported by saved Wiki receipt timestamps."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor.config import Config
from ge_advisor.engine.shadow import HOUR, HOUR_KNOWN_S
from ge_advisor.ingest import flag_suspects
from ml.hourly_regime import DAY, EPOCH, FOLDS
from ml.snapshots import open_snapshot


def receipts(path, lower, upper):
    with open_snapshot(path, market_only=True) as db:
        rows = db.execute(
            "SELECT ts,n_items,fetched_at FROM fetch_log WHERE endpoint='1h' AND http_status=200 "
            "AND ts>=? AND ts<? ORDER BY ts",
            (lower, upper),
        ).fetchall()
    suspects = flag_suspects(((ts, n) for ts, n, _ in rows), Config().suspect_share)
    return {ts: f for ts, n, f in rows if n and ts not in suspects}


def window_receipt(tape, issue, offsets):
    """Timestamp of the last required actual receipt; missing bars leave the window unsupported."""
    dates = [tape.get(issue + k * HOUR) for k in offsets]
    return None if None in dates else max(dates)


def audit(post, pilot):
    pre = receipts(pilot, EPOCH - 168 * HOUR, EPOCH)
    tape = receipts(post, EPOCH, FOLDS[-1] + 7 * DAY)
    last_issue = min(max(tape) + HOUR, max(tape.values()) // HOUR * HOUR)
    result = []
    for start in FOLDS:
        end = min(start + 7 * DAY, last_issue + HOUR)
        train_by = start - 4 * HOUR
        train = [
            window_receipt(tape, t, range(-13, 3))
            for t in range(EPOCH + 13 * HOUR, start, HOUR)
            if t + 2 * HOUR + HOUR_KNOWN_S < train_by
        ]
        issues = [(t, window_receipt(tape, t, range(-13, -1))) for t in range(start, end, HOUR)]
        result.append(
            {
                "fit_utc": datetime.fromtimestamp(start, UTC).isoformat(),
                "pilot_hours_fetched_before_fit": sum(f < start for f in pre.values()),
                "post_training_windows_with_complete_bars": sum(f is not None for f in train),
                "post_training_windows_received_before_fit_embargo": sum(
                    f is not None and f < train_by for f in train
                ),
                "issue_clocks": len(issues),
                "complete_feature_windows": sum(f is not None for _, f in issues),
                "feature_windows_received_before_issue": sum(
                    f is not None and f < t for t, f in issues
                ),
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("post", type=Path)
    parser.add_argument("pilot", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.post, args.pilot), indent=2))
