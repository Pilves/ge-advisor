"""R22's pre-registered re-test of the A8 points table (R22 §11). A stub: it says what the test
needs and whether this copy of the database can already provide it. It does not run the test.

    uv run --group ml python -m ml.retest <db>

The procedure and its decision rule, unchanged from R22, are in ml/README.md ("The pre-registered
re-test"). It needs the research replay harness (R7's engine pool and sim4 simulator, R22's
t1_* scripts), which lives outside this repository.
"""

import argparse
import time
from pathlib import Path

from ml.snapshots import open_snapshot

RESEARCH = Path.home() / ".local/share/ge-advisor/dev/research"
# R22's data ended with the 5m buckets of 2026-11-18; the new period starts the next UTC day.
NEW_FROM = 1795046400  # 2026-11-19T00:00Z
NEW_DAYS = 14
LABEL_S = 6 * 3600 + 5 * 60  # A8's label (the ask rests 6 h) and its embargo
NEEDS_5M_TO = NEW_FROM + NEW_DAYS * 86400 + LABEL_S
HARNESS = (
    "r7/common.py",
    "r7/sim4.py",
    "r7/replay.py",
    "r22/t1_build.py",
    "r22/t1_model.py",
    "r22/t1_additive.py",
    "r22/t1_shipped.py",
)
RULE = (
    "Approve if, on the new weeks alone, A8 beats live under both touch models by more than 2 "
    "day-SEs with the plan's sizing, and loses no more than 10K per session under r2:0.2."
)


def utc(ts: int) -> str:
    return time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(ts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("db", type=Path, help="a copy of the app's database (opened read-only)")
    ap.add_argument(
        "--account-db", type=Path, help="optional private backup paired with a split market backup"
    )
    args = ap.parse_args(argv)
    with open_snapshot(args.db, args.account_db, market_only=True) as conn:
        first, newest = conn.execute("SELECT min(ts), max(ts) FROM bucket_5m").fetchone()
    missing = [p for p in HARNESS if not (RESEARCH / p).exists()]
    print("R22 §11 re-test of A8 (pre-registered; not run by this stub)")
    print(f"  decision rule: {RULE}")
    print(f"  needs 5m buckets from {utc(NEW_FROM)} to {utc(NEEDS_5M_TO)} in one copy")
    coverage = f"{utc(first)} .. {utc(newest)}" if first is not None else "none yet"
    print(f"  this copy: 5m buckets {coverage}")
    print(
        f"  replay harness under {RESEARCH}: "
        + ("present" if not missing else f"missing {missing}")
    )
    ready = first is not None and first <= NEW_FROM and newest >= NEEDS_5M_TO and not missing
    if ready:
        print("  ready: run the procedure in ml/README.md by hand, without changing A8")
    else:
        print(
            f"  not ready: the first copy that can hold the data is taken after {utc(NEEDS_5M_TO)}"
        )
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
