"""Run the registered five-day funded comparison after each required public prefix arrives."""

import argparse
import fcntl
import hashlib
import json
import math
import sqlite3
import statistics
import string
import subprocess
import sys
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from ml import wiki_5m_audit as archive
from ml.native_vintages import save_json
from ml.october_wallet_source import MAIN, digest

ROOT = Path.home() / ".local/share/ge-advisor/dev/research/r35"
DEFAULT_SCORER = Path.home() / "projects/.worktrees/ge-advisor-scorer"
BASE = Path(__file__).resolve().parents[1]
PROTOCOL = BASE / "research/r35/october-wallet-protocol.md"
PROTOCOL_SHA = "730f705aad7908786a3e407184a8ba1af2de58f333b542abe0aabe198dd7c3b1"
SCORER_REV = "53e67cfd35311a9b2c85102506d459d845eca15c"
ARMS = ("engine", "frequency", "warm", "marked")
FILLS = ("half", "full")
START = MAIN.fit_day
END = MAIN.score_end - 1800
DAY = 86400
CAPITAL = 100_000_000
SLOTS = 8


def utc(epoch):
    return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_bytes())


def require(value, reason):
    if not value:
        raise ValueError(reason)


def checked_metrics(data, *, start=START, end=END):
    """Reconcile final cash, both prices for leftovers, and every midnight against the totals."""
    hours = SLOTS * (end - start) / 3600
    require(data["available_slot_hours"] == hours, "Available slot-hour denominator changed")
    require(
        set(data["daily"]) == {str(t) for t in range(start, end, DAY)},
        "Expected every UTC account day",
    )
    for day in data["daily"].values():
        require(day["hours"] == 24, "Partial day in October wallet")
        for value in ("primary", "mtm"):
            require(
                day[f"{value}_per_available_slot_hour"] == day[f"{value}_gain_gp"] / (SLOTS * 24),
                "Daily GP rate does not reconcile",
            )
    for value, mark in (
        ("primary", "left_lower_of_cost_or_closing_gp"),
        ("mtm", "left_closing_instant_sell_gp"),
    ):
        total = data["after_sale_cash_gp"] - CAPITAL + data[mark]
        require(
            total
            == data[f"{value}_gp"]
            == sum(x[f"{value}_gain_gp"] for x in data["daily"].values())
            and data[f"{value}_per_available_slot_hour"] == total / hours,
            "Daily or terminal wallet value does not reconcile",
        )
    require(
        data["after_sale_cash_gp"] == data["cash_before_sale_gp"] + data["sale_proceeds_gp"]
        and data["after_sale_cash_gp"] >= 0
        and data["left_units"] >= 0
        and data["left_cost_gp"] >= 0
        and 0
        <= data["left_lower_of_cost_or_closing_gp"]
        <= min(data["left_closing_instant_sell_gp"], data["left_cost_gp"]),
        "Invalid terminal cash or inventory",
    )
    occupied = data["occupied_slot_hours"]
    require(0 <= occupied <= hours, "Occupied time exceeds the account window")
    expected_rate = data["primary_gp"] / occupied if occupied else None
    require(expected_rate == data["primary_per_occupied_slot_hour"], "Occupied GP rate changed")


def contrast(candidate, baseline, *, all_positive_key="all_five_days_positive"):
    diff = {}
    checks = {}
    for fill in FILLS:
        a, b = candidate[fill], baseline[fill]
        cash = a["after_sale_cash_gp"] - b["after_sale_cash_gp"]
        diff[fill] = {"closing_cash_difference_gp": cash}
        checks[f"cash_{fill}"] = cash >= 0
        for value in ("primary", "mtm"):
            key = f"{value}_per_available_slot_hour"
            days = {
                utc(int(t))[:10]: a["daily"][t][key] - b["daily"][t][key]
                for t in sorted(a["daily"])
            }
            mean = statistics.fmean(days.values())
            se = statistics.stdev(days.values()) / math.sqrt(len(days))
            delta = a[key] - b[key]
            diff[fill][value] = {
                "window_difference": delta,
                "paired_days": days,
                "mean": mean,
                "day_standard_error": se,
                "mean_minus_two_se": mean - 2 * se,
                "positive_days": sum(v > 0 for v in days.values()),
                all_positive_key: all(v > 0 for v in days.values()),
            }
            checks[f"{value}_{fill}_positive"] = delta > 0
            if fill == "half":
                checks[f"{value}_half_daily_lower_positive"] = mean - 2 * se > 0
    return {"fills": diff, "checks": checks, "passes": all(checks.values())}


def summarize(arm_paths):
    require(set(arm_paths) == set(ARMS), "All four complete funded arms are required")
    arms, fingerprints = {}, {}
    common = None
    missing = None
    for arm in ARMS:
        source = arm_paths[arm]
        raw = source.read_bytes()
        fingerprints[arm] = hashlib.sha256(raw).hexdigest()
        require(
            source.with_suffix(source.suffix + ".sha256").read_text().strip() == fingerprints[arm],
            "Wallet file differs from its published receipt",
        )
        result = json.loads(raw)
        identity = result["identity"]
        require(
            (
                identity["arm"],
                identity["start"],
                identity["end"],
                identity["opening_gp"],
                identity["slots"],
                identity["protocol_sha256"],
                identity["scorer_revision"],
            )
            == (arm, START, END, CAPITAL, SLOTS, PROTOCOL_SHA, SCORER_REV),
            "Wrong scorer, policy, date, account or protocol",
        )
        shared = {
            k: identity[k]
            for k in (
                "market_sha256",
                "source_manifest_sha256",
                "fit_manifest_sha256",
                "train_market_sha256",
                "train_manifest_sha256",
                "source_receipts_sha256",
                "catalogue_sha256",
                "engine_tree_sha256",
                "scorer_tree_sha256",
                "scorer_ml_tree_sha256",
                "scorer_code_sha256",
                "adapter_sha256",
            )
        }
        assets = identity["asset_sha256"]
        require(set(assets) == set(ARMS) - {"engine"}, "Unexpected model set")
        for h in (*shared.values(), *assets.values()):
            require(len(h) == 64 and set(h) <= set(string.hexdigits[:16]), "Invalid SHA-256")
        shared["asset_sha256"] = assets
        closing = list(range(END, END + 1800, 300))
        require(
            identity["closing"]
            == {"starts": closing, "qualified_starts": closing, "all_six_qualified": True},
            "Incomplete closing-sale evidence",
        )
        require(
            identity["modeled_publication_seconds"] == {"5m": 315, "1h": 3630}
            and identity["cutoff_exclusive"] == START - 7200
            and identity["phase"] == "october-development",
            "Wrong embargo or market timing",
        )
        require(
            (identity["schedule"], identity["offers"], identity["receipt_mode"])
            == ("always", "engine", "auto")
            and identity["participation"] == list(FILLS),
            "Wrong schedule, offer management, receipts or fill assumptions",
        )
        actual_missing = result["meta"]["missing_or_suspect_buckets"]
        require(not set(closing).intersection(actual_missing), "Closing sale saw missing coverage")
        if common is None:
            common, missing = shared, actual_missing
        require(common == shared and missing == actual_missing, "Arms saw different inputs")
        require(set(result["touches"]) == set(FILLS), "Missing registered participation")
        arms[arm] = {}
        for fill in FILLS:
            metrics = result["touches"][fill]["metrics"]
            checked_metrics(metrics)
            arms[arm][fill] = {k: v for k, v in metrics.items() if k != "dates"}
            rate = metrics["primary_per_available_slot_hour"]
            arms[arm][fill].update(reaches_50k=rate >= 50_000, reaches_100k=rate >= 100_000)
    comparisons = {
        f"{arm}_vs_{control}": contrast(arms[arm], arms[control])
        for arm, control in (
            ("warm", "engine"),
            ("warm", "frequency"),
            ("marked", "engine"),
            ("marked", "frequency"),
            ("marked", "warm"),
        )
    }
    return {
        "protocol_sha256": PROTOCOL_SHA,
        "source_identity": common,
        "wallet_files_sha256": fingerprints,
        "missing_or_suspect_buckets": missing,
        "arms": arms,
        "comparisons": comparisons,
        "marked_passes_both_controls": all(
            comparisons["marked_vs_" + c]["passes"] for c in ("engine", "frequency")
        ),
    }


def handoff(root, out, result, issue=""):
    marker = (
        "<!-- october-wallet-" + PROTOCOL_SHA[:14] + ("-error" if issue else "-complete") + " -->"
    )
    if issue:
        body = (
            f"The registered October wallet comparison stopped at {issue}. "
            "The study record gives the error and stage."
        )
    else:
        lines = []
        for arm in ARMS:
            vals = [
                f"{result['arms'][arm][f]['primary_per_available_slot_hour']:,.0f}" for f in FILLS
            ]
            lines.append(f"{arm} {' / '.join(vals)}")
        body = (
            "On October 18–22, after-tax GP per available slot-hour, with leftover stock at the "
            "lower of cost and closing price and at half/full participation, was "
            + ", ".join(lines)
            + ". The marked training objective "
            + ("passed" if result["marked_passes_both_controls"] else "missed")
            + " the registered five-day comparison against the engine and item frequency."
        )
    with (root / "FOR_CLAUDE.md").open("a+") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        fp.seek(0)
        if marker not in fp.read():
            fp.write(
                f"\n## October funded picks · {utc(time.time())}\n\n{body} "
                f"[Study record]({out.relative_to(root)})\n\n{marker}\n"
            )


def archive_progress(required):
    with closing(archive.readonly(archive.ROOT / "requests.db")) as con:
        start, end, cursor, not_before_ms = con.execute(
            "SELECT start_ts,end_ts,next_ts,not_before_ms FROM progress WHERE id=1"
        ).fetchone()
        first, last = con.execute(
            "SELECT min(started_ms),max(received_ms) FROM attempts"
        ).fetchone()
        last_row = con.execute("SELECT outcome FROM attempts ORDER BY id DESC LIMIT 1").fetchone()
    require(
        (start, end) == (archive.FIRST, archive.END)
        and start <= cursor <= end
        and cursor % 300 == 0,
        "Wrong official five-minute archive or invalid cursor",
    )
    done = (cursor - start) // 300
    pace = (last - first) / (1000 * max(done - 1, 1)) if done > 1 else 3.2
    needed = max(0, (required - cursor) // 300)
    now = time.time()
    # The downloader provisionally reserves a ten-minute cooldown before *each* HTTP call.
    cooling = last_row and last_row[0] != "in_flight"
    next_request = max(now, not_before_ms / 1000) if cooling else now
    ready = next_request + needed * max(3.2, pace) if needed else now
    return {
        "next_start": cursor,
        "starts_until_stage": needed,
        "observed_seconds_per_request": round(pace, 3),
        "last_request_utc": utc(last / 1000) if last else None,
        "estimated_ready_utc": utc(ready),
    }


def wait_for(area, stage, poll):
    required = MAIN.starts(stage, "5m")[-1] + 300
    while True:
        try:
            info = archive_progress(required)
        except sqlite3.OperationalError as error:
            if getattr(error, "sqlite_errorcode", 0) & 255 not in (
                sqlite3.SQLITE_BUSY,
                sqlite3.SQLITE_LOCKED,
            ):
                raise
            info = {"transient_db_read": str(error)}
        if info.get("next_start", 0) >= required:
            return
        save_json(
            area / "status.json",
            {"stage": "waiting_for_" + stage + "_source", "updated_utc": utc(time.time()), **info},
        )
        time.sleep(poll)


def command(area, name, args):
    if args[0] == "ml.october_wallet_score":
        # r49 must see only its own pinned ML and engine imports.
        argv = [sys.executable, "-I", "-B", BASE / "ml/october_wallet_score.py", *args[1:]]
    else:
        argv = [sys.executable, "-B", "-m", *args]
    started = utc(time.time())
    with (area / (name + ".log")).open("a") as log:
        log.write(f"\n[{started}] {name}\n")
        log.flush()
        with subprocess.Popen(argv, cwd=BASE, stdout=log, stderr=subprocess.STDOUT) as child:
            save_json(
                area / "status.json", {"stage": name, "started_utc": started, "pid": child.pid}
            )
            if code := child.wait():
                raise subprocess.CalledProcessError(code, argv)


def transient(error):
    if isinstance(error, subprocess.CalledProcessError):
        return error.returncode in (75, -9, -15)
    if isinstance(error, sqlite3.OperationalError):
        return (getattr(error, "sqlite_errorcode", 0) & 255) in (
            sqlite3.SQLITE_BUSY,
            sqlite3.SQLITE_LOCKED,
        )
    return isinstance(error, BlockingIOError)


def run(root, scorer, poll):
    require(digest(PROTOCOL) == PROTOCOL_SHA, "Registered October protocol differs")
    area = root / "october-wallet"
    area.mkdir(parents=True, exist_ok=True)
    with (area / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        paths = {arm: area / (arm + ".json") for arm in ARMS}
        train, fit, score = (area / name for name in ("train", "fit", "score"))
        final = area / "results.json"
        try:
            for stage, folder in (("train", train), ("score", score)):
                if not folder.exists():
                    wait_for(area, stage, poll)
                cmd = ["ml.october_wallet_source", stage, "--output", folder]
                if stage == "score":
                    cmd += ["--train-dir", train]
                command(area, "materialize_" + stage, cmd)
                if stage == "train":
                    command(
                        area,
                        "fit",
                        ["ml.october_wallet_fit", "--train-dir", train, "--output", fit],
                    )
            for arm, path in paths.items():
                command(
                    area,
                    "wallet_" + arm,
                    [
                        "ml.october_wallet_score",
                        "--scorer",
                        scorer,
                        "--score-source",
                        score,
                        "--fit",
                        fit,
                        "--protocol",
                        PROTOCOL,
                        "--arm",
                        arm,
                        "--scratch",
                        area / "scratch",
                        "--output",
                        path,
                    ],
                )
            result = summarize(paths)
            if final.exists():
                require(read(final) == result, "Existing funded results differ on verification")
            else:
                save_json(final, result)
            handoff(root, final, result)
            save_json(
                area / "status.json",
                {
                    "stage": "complete",
                    "results_sha256": digest(final),
                    "finished_utc": utc(time.time()),
                },
            )
        except Exception as error:
            current = read(area / "status.json") if (area / "status.json").is_file() else {}
            state = {
                "stage": current.get("stage"),
                "error": str(error),
                "updated_utc": utc(time.time()),
            }
            save_json(area / "last-error.json", state)
            if transient(error):
                raise
            save_json(
                area / "status.json", {**state, "stage": "failed", "failed_stage": state["stage"]}
            )
            handoff(root, area / "last-error.json", None, state["stage"] or "startup")
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--scorer", type=Path, default=DEFAULT_SCORER)
    p.add_argument("--poll", type=int, default=120)
    args = p.parse_args()
    if args.poll < 1:
        p.error("Positive poll interval required")
    try:
        run(args.root.resolve(), args.scorer.resolve(), args.poll)
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(75 if transient(error) else 65)
