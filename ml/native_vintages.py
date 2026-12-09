"""Retain only the public market member of completed November 20–26 research release snapshots."""

import argparse
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor import db
from ge_advisor.config import Config
from ge_advisor.ingest import TRAILING_N, bucket_stale_after_s, flag_suspects
from ml.snapshots import _uri, open_snapshot

FIRST_ISSUE = int(datetime(2026, 11, 20, tzinfo=UTC).timestamp())
ISSUE_END = FIRST_ISSUE + 7 * 86400
START = FIRST_ISSUE - 2 * 3600
FINAL_EXIT = ISSUE_END + 5 * 3600
STOP = FINAL_EXIT + 15 * 60
GRACE_END = STOP + 86400
PER_DAY_LIMIT = 128
RELEASE = re.compile(r"(\d{8}T\d{6}Z)-[a-z0-9_]{8}")
SHA = re.compile(r"[0-9a-f]{64}")
REV = re.compile(r"[0-9a-f]{40}")
STATE = Path.home() / ".local/share/ge-advisor/releases"
ROOT = Path.home() / ".local/share/ge-advisor/ml/native-vintages-20261120"


def sync_dir(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, value):
    tmp = path.with_name("." + path.name + ".part")
    with tmp.open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle)
    tmp.replace(path)
    sync_dir(path.parent)


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pin(source, target):
    """Never write through a hard link. The updater publishes immutable backup members."""
    try:
        os.link(source, target, follow_symlinks=False)
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.EMLINK):
            raise
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
            dst.flush()
            os.fsync(dst)


def revision_fields(state, folder):
    try:
        previous = json.loads((state / "previous.json").read_bytes())
    except (OSError, ValueError):
        return {}
    if not isinstance(previous, dict) or previous.get("backup") != str(folder):
        return {}
    if not isinstance(previous.get("rev"), str) or not REV.fullmatch(previous["rev"]):
        return {}
    result = {"pre_release_revision": previous["rev"]}
    if isinstance(previous.get("target"), str) and REV.fullmatch(previous["target"]):
        result["intended_next_revision"] = previous["target"]
    return result


def market_digest(marker):
    metadata = json.loads(marker.read_bytes())
    if not isinstance(metadata, dict) or not isinstance(metadata.get("sha256"), dict):
        raise ValueError("Invalid release completion marker")
    sha = metadata["sha256"].get("market.db")
    if metadata.get("version") not in (1, 2) or not isinstance(sha, str) or not SHA.fullmatch(sha):
        raise ValueError("Missing public market digest in the completed release marker")
    return sha


def public_market(folder):
    source = folder / "set/market.db"
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Missing regular split market file for {folder.name}")
    # Reject an incorrect file role before inspecting its tables or copying its bytes.
    with source.open("rb") as handle:
        header = handle.read(72)
    if header[:16] != b"SQLite format 3\0" or int.from_bytes(header[68:72], "big") != db.MARKET_ID:
        raise ValueError(f"Expected a split public market file for {folder.name}")
    # The literal public filename and application marker must also have exactly the public tables.
    with open_snapshot(source, market_only=True):
        pass
    return source


def capture_release(folder, target, stamp, source_sha, revisions, clock, records):
    source = public_market(folder)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=target.parent) as staging:
        stage = Path(staging)
        full = stage / "full.db"
        pin(source, full)
        if file_hash(full) != source_sha:
            raise ValueError(
                f"Public market digest differs from the release marker for {folder.name}"
            )
        compact = stage / "market.db"
        with open_snapshot(full, market_only=True) as src, closing(sqlite3.connect(compact)) as out:
            out.execute(f"PRAGMA application_id={db.MARKET_ID}")
            out.execute(f"PRAGMA user_version={src.execute('PRAGMA user_version').fetchone()[0]}")
            out.execute("PRAGMA temp_store=MEMORY")
            out.execute("ATTACH DATABASE ? AS source", (_uri(full),))
            for (ddl,) in src.execute(
                "SELECT sql FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ):
                out.execute(ddl)
            for table in ("items", "latest"):
                out.execute(f"INSERT INTO main.{table} SELECT * FROM source.{table}")
            out.commit()
            newest = src.execute(
                "SELECT max(ts) FROM fetch_log WHERE endpoint='5m' AND http_status=200 "
                "AND n_items>0 AND fetched_at>=ts+300 AND fetched_at<=?",
                (int(clock()),),
            ).fetchone()[0]
            record = {
                "release": folder.name,
                "release_started_at": stamp,
                "source_market_sha256": source_sha,
                "catalogue_sha256": file_hash(compact),
                "newest_closed_nonempty_5m": newest,
                "items": out.execute("SELECT count(*) FROM main.items").fetchone()[0],
                "latest_rows": out.execute("SELECT count(*) FROM main.latest").fetchone()[0],
                "archived_at": int(clock()),
                **revisions,
            }
        if record["archived_at"] >= STOP:
            raise TimeoutError("Capture interval expired before publication")
        identical = next(
            (r for r in records.values() if r["catalogue_sha256"] == record["catalogue_sha256"]),
            None,
        )
        if identical is not None:
            old = target.parent / identical["release"] / "market.db"
            if file_hash(old) != record["catalogue_sha256"]:
                raise ValueError("Previously archived catalogue digest changed")
            compact.unlink()
            pin(old, compact)
        if market_digest(folder / "set/backup.json") != source_sha:
            raise ValueError("Public release digest changed during capture")
        save_json(stage / "source.json", record)
        stage.rename(target)
        sync_dir(target.parent)
    return record


def promote_daily(root, records):
    """Publish matching full file and provenance together; only unlink our old full-file links."""
    days = {}
    for r in records:
        day = datetime.fromtimestamp(r["release_started_at"], UTC).date().isoformat()
        days.setdefault(day, []).append(r["release"])
    for day, names in days.items():
        names.sort()
        newest = root / "releases" / names[-1]
        if not (newest / "full.db").is_file():
            raise ValueError(f"Missing latest daily public checkpoint for {day}")
        daily = root / "daily" / day
        dest = Path("../releases") / newest.name
        if not daily.is_symlink() or daily.readlink() != dest:
            temporary = daily.with_name("." + day + ".part")
            temporary.unlink(missing_ok=True)
            temporary.symlink_to(dest, target_is_directory=True)
            temporary.replace(daily)
            sync_dir(daily.parent)
        for old in names[:-1]:
            (root / "releases" / old / "full.db").unlink(missing_ok=True)


def coverage(records, now):
    cutoff = min(now, STOP)
    freshness = bucket_stale_after_s("5m", Config())
    clocks = []
    for ts in range(FIRST_ISSUE, min(ISSUE_END, cutoff + 1), 3600):
        prior = [r for r in records if r["archived_at"] < ts]
        best = max(prior, key=lambda r: (r["release_started_at"], r["release"]), default=None)
        bar = best["newest_closed_nonempty_5m"] if best else None
        status = "no_preissue_archive"
        if best:
            status = (
                "preissue_source_available"
                if bar is not None and 300 <= ts - bar <= freshness
                else "stale_preissue_source"
            )
        clocks.append({"issue": ts, "status": status, "release": best["release"] if best else None})
    return clocks


def outcome_coverage(path, now):
    """The final five-minute and hourly receipts must each name an accepted, populated bar."""
    evidence = {}
    with open_snapshot(path, market_only=True) as conn:
        for endpoint, seconds, delay in (("5m", 300, 15), ("1h", 3600, 0)):
            first = FINAL_EXIT - seconds
            rows = conn.execute(
                "SELECT ts,n_items,fetched_at FROM fetch_log WHERE endpoint=? AND http_status=200 "
                "AND n_items>0 AND ts>=? AND fetched_at>=ts+? AND fetched_at<=? ORDER BY ts",
                (endpoint, first - 2 * TRAILING_N * seconds, seconds, now),
            ).fetchall()
            excluded = flag_suspects(((ts, n) for ts, n, _ in rows), Config().suspect_share)
            for ts, _, receipt in rows:
                if ts < first or receipt < FINAL_EXIT + delay or ts in excluded:
                    continue
                if conn.execute(
                    f"SELECT 1 FROM bucket_{endpoint} WHERE ts=? AND "
                    "((avg_low>0 AND low_vol>0) OR (avg_high>0 AND high_vol>0)) LIMIT 1",
                    (ts,),
                ).fetchone():
                    evidence[endpoint] = {"ts": ts, "fetched_at": receipt}
                    break
            else:
                return None
    return evidence


def retain_outcome(root, source, record, now, clock, marker=None):
    evidence = outcome_coverage(source, now)
    if not evidence:
        return False
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=root / "releases") as d:
        stage = Path(d)
        full = stage / "full.db"
        pin(source, full)
        sha = record["source_market_sha256"]
        if file_hash(full) != sha or (marker is not None and market_digest(marker) != sha):
            raise ValueError("Final public market file or completion marker changed")
        if outcome_coverage(full, now) != evidence:
            raise ValueError("Accepted final bars changed while pinning the public market copy")
        captured = int(clock())
        if captured >= GRACE_END:
            return False
        save_json(
            stage / "source.json",
            {**record, "outcome_archived_at": captured, "accepted_bars": evidence},
        )
        stage.rename(root / "outcome")
        sync_dir(root)
    return True


def scan(state, root, *, clock=time.time):
    now = int(clock())
    releases = root / "releases"
    releases.mkdir(exist_ok=True)
    (root / "daily").mkdir(exist_ok=True)
    # Only transient folders created by this single-writer archive can remain after interruption.
    for entry in releases.glob(".stage-*"):
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
    records = {p.parent.name: json.loads(p.read_bytes()) for p in releases.glob("*/source.json")}
    status_file = root / "coverage.json"
    previous = json.loads(status_file.read_bytes()) if status_file.exists() else {}
    current = []
    failures = {}
    outcome = root / "outcome/source.json"
    if outcome.exists() != (root / "outcome/full.db").is_file():
        raise ValueError("Incomplete final-outcome archive")
    if STOP <= now < GRACE_END and not outcome.exists():
        # An ordinary capture, including one published by the previous watcher, may suffice.
        for r in sorted(records.values(), key=lambda v: v["release"], reverse=True):
            if r["archived_at"] < FINAL_EXIT + 15:
                continue
            full = releases / r["release"] / "full.db"
            if full.is_file() and retain_outcome(root, full, r, now, clock):
                break
    backups = state / "backups"
    read_releases = now < GRACE_END and (now < STOP or not outcome.exists())
    if read_releases and not backups.is_dir():
        raise ValueError("The completed release backup directory is missing")
    for folder in sorted(backups.iterdir()) if read_releases else ():
        match = RELEASE.fullmatch(folder.name)
        if not match or folder.is_symlink() or (folder / "set").is_symlink():
            continue
        try:
            stamp = int(
                datetime.strptime(match[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC).timestamp()
            )
        except ValueError:
            continue
        if not START <= stamp < min(GRACE_END, now + 1):
            continue
        if now >= STOP and (outcome.exists() or now >= GRACE_END):
            continue
        marker = folder / "set/backup.json"
        try:
            if not marker.is_file() or marker.is_symlink():
                continue
        except PermissionError:
            # The release producer exports ownership after finishing the backup.
            continue
        try:
            current.append(folder.name)
            sha = market_digest(marker)
            revisions = revision_fields(state, folder)
            dest = releases / folder.name
            if now >= STOP:
                # A grace-period backup supplies outcomes only. No additional metadata vintages.
                provenance = {
                    "release": folder.name,
                    "release_started_at": stamp,
                    "source_market_sha256": sha,
                    **revisions,
                }
                retain_outcome(root, public_market(folder), provenance, now, clock, marker)
                continue
            if folder.name not in records:
                if sum(n[:8] == folder.name[:8] for n in records) >= PER_DAY_LIMIT:
                    raise ValueError("Daily archive bound reached; further vintages are unverified")
                records[folder.name] = capture_release(
                    folder, dest, stamp, sha, revisions, clock, records
                )
            elif folder.name in records:
                r = records[folder.name]
                if r["source_market_sha256"] != sha:
                    raise ValueError(f"Completed release marker changed for {folder.name}")
                if revisions and "pre_release_revision" not in r:
                    r.update(revisions)
                    save_json(dest / "source.json", r)
        except (FileNotFoundError, PermissionError):
            # The release updater may prune this completed set between discovery and pinning.
            failures[folder.name] = "Source unavailable before capture completed"
        except (ValueError, sqlite3.DatabaseError, TimeoutError) as exc:
            failures[folder.name] = str(exc)
    values = list(records.values())
    promote_daily(root, values)
    gaps = previous.get("unverified_rotation_gaps", [])
    last_seen = previous.get("visible_releases", [])
    if last_seen and len(current) >= 3 and not set(current).intersection(last_seen):
        gap = {"last_previously_visible": max(last_seen), "first_now_visible": min(current)}
        if gap not in gaps:
            gaps.append(gap)
    if outcome.exists():
        terminal = {"status": "ready", "source": "outcome/source.json"}
    elif now >= GRACE_END:
        terminal = {"status": "missing_at_expiry"}
    elif now >= STOP:
        terminal = {"status": "awaiting_outcome_backup"}
    else:
        terminal = {"status": "collecting"}
    status = {
        "checked_at": now,
        "outcome_deadline": GRACE_END,
        "terminal_outcome": terminal,
        "deadline": STOP,
        "archived_releases": len(records),
        "visible_releases": current,
        "failed_releases": failures,
        "unverified_rotation_gaps": gaps,
        "elapsed_issue_coverage": coverage(values, now),
    }
    if status != previous:
        save_json(status_file, status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Another native-vintage capture is running.\n")
        while True:
            status = scan(STATE, ROOT, clock=time.time)
            if status["failed_releases"]:
                print("Public release capture incomplete; see coverage.json", file=sys.stderr)
            terminal = status["terminal_outcome"]["status"]
            if args.once or terminal in ("ready", "missing_at_expiry"):
                print(f"Public release vintages {status['archived_releases']}. Outcome {terminal}.")
                if status["failed_releases"] or terminal == "missing_at_expiry":
                    raise SystemExit(1)
                return
            # At expiry the scan records a missing terminal tape without rereading any source.
            time.sleep(min(60, max(0, GRACE_END - time.time())))


if __name__ == "__main__":
    main()
