"""Capture and grade the registered December banking and pricing trials offline."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

PIN = "bc0014a159b9cdd95f1646cf78a3c03a8c3a57ee"
DATES = ("2026-12-09", "2026-12-11", "2026-12-13")
ARMS = ("native_short", "bank_fifo", "recent_flow")
DATA = Path.home() / ".local/share/ge-advisor"
ROOT = DATA / "ml/bank-relist-forward-20261209"
R65 = DATA / "dev/research/r65"
FINISHED = re.compile(r"(\S+) refresh rc=\d+ (\d{8}T\d{4}Z)$")


@dataclass(frozen=True)
class Trial:
    pin: str
    dates: tuple[str, ...]
    arms: tuple[str, ...]
    root: Path
    first_capture: str
    expires: str
    price_sha256: str | None = None


BANKING = Trial(PIN, DATES, ARMS, ROOT, "20261207T1800Z", "2026-12-19")
PRICING = Trial(
    "434838d264c9314402b726edec33c729f034791e",
    ("2026-12-16", "2026-12-19", "2026-12-22"),
    ("native_short", "recent_flow", "flow_price", "learned_price"),
    DATA / "ml/bank-price-forward-20261216",
    "20261214T1800Z",
    "2026-12-28",
    "9ce137989d0e70f5aca91bee9a0ce2a9a21c799735afa4345b4315a83f3c4cab",
)
PRICE_MODEL = Path("ml/artifacts/bank-relist-price-20261121.json")
PRICE_QUALIFICATION = "0339b550fda4feaf3141ed4646c3c15926487bce48f79c2e65ecb60a117715e1"


def start(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())


def close_time(day):
    return start(day) + 58 * 3600 + 30


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save(path, data):
    from ml.ranker_refit_build import write_json

    write_json(path, data)


def archive(root, r65, now, trial=BANKING):
    """R65 logs refresh only after SQLite backup and integrity check finish."""
    from ge_advisor.db import MARKET_ID
    from ml.snapshots import open_snapshot

    target = root / "captures"
    target.mkdir(exist_ok=True)
    completed = {}
    for line in (r65 / "daily.log").read_text().splitlines():
        if match := FINISHED.fullmatch(line):
            stamp = match[2]
            finished = int(datetime.fromisoformat(match[1]).timestamp())
            if stamp >= trial.first_capture and finished <= now:
                completed[stamp] = finished
    for stamp, finished in sorted(completed.items()):
        source = r65 / "market" / f"market-daily-{stamp}.db"
        destination = target / stamp
        if destination.exists() or not source.is_file():
            continue
        with tempfile.TemporaryDirectory(dir=target) as temp:
            bundle = Path(temp) / "bundle"
            bundle.mkdir()
            with open_snapshot(source, market_only=True) as db:
                if db.execute("PRAGMA application_id").fetchone()[0] != MARKET_ID:
                    raise ValueError(f"Expected a dedicated R65 market backup: {source.name}")
                last, last_bucket = db.execute(
                    "SELECT MAX(fetched_at), MAX(ts) FROM fetch_log WHERE endpoint='5m' AND "
                    "http_status=200 AND revised=0 AND n_items>0 AND fetched_at>=ts+300"
                ).fetchone()
                catalogue = db.execute("SELECT COUNT(*), MAX(updated_at) FROM items").fetchone()
                last_tick = db.execute("SELECT MAX(fetched_at) FROM latest").fetchone()[0]
                if (
                    not last
                    or not catalogue[0]
                    or not catalogue[1]
                    or max(last, catalogue[1], last_tick or 0) > finished
                ):
                    raise ValueError(f"Undated or future rows in {source.name}")
                # Both tables are consumed by the archived market clock. Preserve tick arrivals.
                with closing(sqlite3.connect(bundle / "catalogue.db")) as compact:
                    compact.execute("ATTACH DATABASE ? AS src", (source.as_uri() + "?immutable=1",))
                    for table in ("items", "latest"):
                        compact.execute(
                            f"CREATE TABLE {table} AS SELECT * FROM src.{table} ORDER BY item_id"
                        )
                    compact.commit()
            full_hash = digest(source)
            if any(
                last > close_time(day) and not (root / day / "inputs.json").exists()
                for day in trial.dates
            ):
                subprocess.run(["cp", "--reflink=auto", source, bundle / "market.db"], check=True)
                if digest(bundle / "market.db") != full_hash:
                    raise ValueError(f"Market changed during capture: {source.name}")
            save(
                bundle / "receipt.json",
                dict(
                    filename=source.name,
                    stamp=stamp,
                    finished=finished,
                    last_5m_receipt=last,
                    last_5m_bucket=last_bucket,
                    catalogue_stamp=catalogue[1],
                    catalogue_count=catalogue[0],
                    market_sha256=full_hash,
                    catalogue_sha256=digest(bundle / "catalogue.db"),
                ),
            )
            bundle.rename(destination)
    captured = {p.parent.name: read(p) for p in target.glob("*/receipt.json")}
    # A known completed backup could have rotated during downtime. Keep that evidence
    # visible; a restored original can fill the gap on a later pass.
    for stamp, finished in completed.items():
        captured.setdefault(stamp, dict(stamp=stamp, finished=finished, rotated=True))
    return [captured[stamp] for stamp in sorted(captured)]


def coverage(db, day):
    from ml.potion_patience_labels import _receipts

    first, end = start(day), close_time(day)
    receipts = _receipts(db, end)
    # The wallet sees only receipts before valuation. Cashout sees only receipts before
    # each next allocation. Also check the clocks with no orders on the tape.
    valuation = end - 2 * 3600 - 30
    missing = [ts for ts in range(first, end - 299, 300) if ts not in receipts]
    late = []
    for allocation in range(valuation + 30, end, 1800):
        next_clock = allocation + 1800
        for ts in range(allocation // 300 * 300 + 300, next_clock - 299, 300):
            if ts in receipts and receipts[ts] >= next_clock:
                late.append(ts)
    issue_gaps = [
        ts
        for ts in range(first, valuation - 300, 300)
        if ts in receipts and receipts[ts] >= valuation
    ]
    # During issues the native screen independently checks staleness and applies its dated
    # 3-day 5m / 30-day hourly warmup. Describe warmup gaps separately from trading receipts.
    last_issue = first + 48 * 3600 - 1800 + 30
    hourly = {
        r[0]
        for r in db.execute(
            "SELECT ts FROM fetch_log WHERE endpoint='1h' AND http_status=200 AND revised=0 "
            "AND n_items>0 AND fetched_at>=ts+3600 AND ts>=? AND fetched_at<?",
            (first, last_issue),
        )
    }
    missing_hourly = [ts for ts in range(first, last_issue - 3599, 3600) if ts not in hourly]
    warmup = {}
    for endpoint, step, days in (("5m", 300, 3), ("1h", 3600, 30)):
        observed = {
            r[0]
            for r in db.execute(
                "SELECT ts FROM fetch_log WHERE endpoint=? AND ts>=? AND ts<? AND "
                "http_status=200 AND revised=0 AND n_items>0 AND fetched_at>=ts+? AND fetched_at<?",
                (endpoint, first - days * 86400, first, step, first + 30),
            )
        }
        warmup[endpoint] = sum(t not in observed for t in range(first - days * 86400, first, step))
    return dict(
        missing_5m=missing,
        missing_issue_1h=missing_hourly,
        after_wallet_valuation=issue_gaps,
        late_unwind_receipts=late,
        warmup_unavailable_at_first_issue=warmup,
    )


def usable(audit):
    return not any(
        audit[k]
        for k in (
            "missing_5m",
            "missing_issue_1h",
            "after_wallet_valuation",
            "late_unwind_receipts",
        )
    )


def inputs(root, day, captures, now, trial=BANKING):
    from ml.snapshots import open_snapshot

    path = root / day / "inputs.json"
    if now <= close_time(day):
        return None, {"status": "awaiting close", "unwind_ends": close_time(day)}
    if path.exists():
        return read(path), None
    present = [c for c in captures if not c.get("rotated") and c["finished"] <= now]
    before = max(
        (c["finished"] for c in present if c["finished"] < start(day) + 30),
        default=int(
            datetime.strptime(trial.first_capture, "%Y%m%dT%H%MZ").replace(tzinfo=UTC).timestamp()
        ),
    )
    lost = [
        c["stamp"]
        for c in captures
        if c.get("rotated") and before <= c["finished"] < start(day) + 48 * 3600 - 1800 + 30
    ]
    if lost:
        return None, dict(status="unresolved catalogues", rotated=lost, unwind_ends=close_time(day))
    tried = {}
    for snap in present:
        stamp = snap["stamp"]
        directory = root / "captures" / stamp
        market = directory / "market.db"
        if (
            snap["finished"] > now
            or snap["last_5m_receipt"] <= close_time(day)
            or snap["last_5m_bucket"] < close_time(day) // 300 * 300
            or not market.exists()
        ):
            continue
        catalogues = [c for c in present if c["stamp"] < stamp]
        if not any(c["catalogue_stamp"] < start(day) + 30 for c in [*catalogues, snap]):
            tried[stamp] = "no catalogue predates the first issue"
            continue
        with open_snapshot(market, market_only=True) as db:
            audit = coverage(db, day)
        if not usable(audit):
            tried[stamp] = audit
            continue
        manifest = dict(
            commit=trial.pin,
            grader_sha256=digest(Path(__file__)),
            market=stamp,
            market_sha256=snap["market_sha256"],
            catalogue_sha256={c["stamp"]: c["catalogue_sha256"] for c in catalogues},
            coverage=audit,
        )
        if trial.price_sha256:
            manifest["price_model_sha256"] = trial.price_sha256
        save(path, manifest)
        return manifest, None
    return None, {
        "status": "unresolved receipts" if tried else "awaiting subsequent checkpoint",
        "unwind_ends": close_time(day),
        "checked": tried,
    }


def checked_model(root, trial):
    model = root / "runtime" / PRICE_MODEL
    if digest(model) != trial.price_sha256 or read(model)["cutoff"] >= start(trial.dates[0]) + 30:
        raise ValueError("Frozen price model differs from its registration")
    return model


def wallet_run(root, day, manifest, trial=BANKING):
    period = root / day
    market = root / "captures" / manifest["market"] / "market.db"
    if manifest["commit"] != trial.pin or digest(market) != manifest["market_sha256"]:
        raise ValueError("Frozen market or replay revision changed")
    catalogue_args = []
    for stamp, expected in sorted(manifest["catalogue_sha256"].items()):
        path = root / "captures" / stamp / "catalogue.db"
        if digest(path) != expected:
            raise ValueError(f"Frozen catalogue changed: {stamp}")
        catalogue_args.extend(["--catalogue", path])
    model = checked_model(root, trial) if trial.price_sha256 else None
    if manifest.get("price_model_sha256") != trial.price_sha256:
        raise ValueError("Model registration differs from the frozen period inputs")
    sources = {}
    for arm in trial.arms:
        stem = f"{day}-{arm}"
        summary, trace = period / f"{stem}.json", period / f"{stem}-detail.json"
        receipt = period / f"{arm}-receipt.json"
        if not receipt.exists():
            invoke(
                root,
                period / f"{arm}.log",
                "ml.bank_relist_wallet",
                "--start",
                day,
                "--arm",
                arm,
                "--market",
                market,
                *catalogue_args,
                *(["--model", model] if arm == "learned_price" else []),
                "--out",
                summary,
                "--detail",
                trace,
            )
            save(receipt, dict(summary_sha256=digest(summary), trace_sha256=digest(trace)))
        sources[stem] = dict(summary_sha256=digest(summary), trace_sha256=digest(trace))
        if sources[stem] != read(receipt):
            raise ValueError(f"Saved wallet changed: {stem}")
        verify_summary(read(summary), day, arm, manifest, trial)
    out = period / "cashout.json"
    if not out.exists():
        invoke(
            root,
            period / "cashout.log",
            "ml.bank_relist_cashout",
            "--summaries",
            period,
            "--market",
            market,
            "--out",
            out,
        )
    cashout = read(out)
    if cashout["source_sha256"] != sources or cashout["market_sha256"] != manifest["market_sha256"]:
        raise ValueError("Cashout and funded wallet inputs differ")
    return period_result(period, day, cashout, trial)


class IncompleteMarket(ValueError):
    """The frozen inputs cannot settle a registered arm under the original rules."""


def invoke(root, log, module, *args):
    with log.open("a") as out:
        process = subprocess.run(
            [sys.executable, "-B", "-m", module, *args],
            cwd=root / "runtime",
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    if process.returncode:
        last = log.read_text().splitlines()[-1:] or [""]
        gaps = (
            "Missing or late bulk receipt",
            "Stale native screen",
            "Stale alternative screen",
            "No catalogue predates",
            "Selected catalogue lacks a strict predecision timestamp",
        )
        if any(reason in last[0] for reason in gaps) or re.fullmatch(r"KeyError: \d+", last[0]):
            raise IncompleteMarket(last[0])
        process.check_returncode()


def verify_summary(data, day, arm, manifest, trial=BANKING):
    expected = dict(
        arm=arm,
        issue_start=start(day),
        issue_stop=start(day) + 48 * 3600,
        valuation=start(day) + 56 * 3600,
        issue_clocks=96,
        slots=8,
        capital_gp=100_000_000,
        model_sha256=trial.price_sha256 if arm == "learned_price" else None,
        market_sha256=manifest["market_sha256"],
    )
    vintages = [h for _, h in sorted(manifest["catalogue_sha256"].items())]
    if (
        any(data[key] != value for key, value in expected.items())
        or data.get("additional_catalogues_sha256", []) != vintages
    ):
        raise ValueError(f"Wallet differs from registration: {day} {arm}")


def period_result(directory, day, cashout, trial=BANKING):
    arms, item_gains = {}, {}
    for arm in trial.arms:
        name = f"{day}-{arm}"
        summary = read(directory / f"{name}.json")
        wallet = summary["result"]
        if trial.price_sha256:
            from ml.bank_reprice_grade import grade_wallet

            item_gains[arm], _, _ = grade_wallet(summary, read(directory / f"{name}-detail.json"))
        unwind = cashout["wallets"][name]
        if (
            unwind["arm"] != arm
            or unwind["valuation_start"] != summary["valuation"]
            or unwind["valuation_stop"] != close_time(day)
        ):
            raise ValueError(f"Wrong unwind close: {name}")
        arms[arm] = dict(
            marked_gain_gp=wallet["marked_gain_gp"],
            cash_gp=wallet["cash_gp"],
            stock_items=unwind["initial_items"],
            stock_basis_gp=wallet["stock_basis_gp"],
            stock_mark_gp=wallet["stock_mark_gp"],
            after_unwind_gain_gp=unwind["ending_marked_gain_gp"],
            collectible_cash_gp=unwind["collectible_cash_gp"],
            remaining_items=unwind["initial_items"] - unwind["fully_liquidated_items"],
            remaining_basis_gp=unwind["remaining_basis_gp"],
            unpriced_basis_gp=unwind["unpriced_basis_gp"],
            remaining_mark_gp=unwind["remaining_mark_gp"],
        )
    if trial.price_sha256:
        return dict(status="graded", **pricing_result(arms, item_gains))
    metrics = ("marked_gain_gp", "after_unwind_gain_gp")
    return dict(
        status="graded",
        arms=arms,
        recent_flow_minus_fifo={
            metric: arms["recent_flow"][metric] - arms["bank_fifo"][metric] for metric in metrics
        },
        versus_native={
            a: {metric: arms[a][metric] - arms["native_short"][metric] for metric in metrics}
            for a in ARMS[1:]
        },
    )


def pricing_result(arms, gains):
    from ml.bank_reprice_grade import compare

    def difference(left, right):
        if gains[left] or gains[right]:
            concentration = compare(gains[left], gains[right])
        else:
            concentration = dict(
                marked_difference_gp=0,
                most_favorable_item_id=None,
                most_favorable_item_gp=0,
                difference_excluding_most_favorable_item_gp=0,
            )
        if (
            concentration["marked_difference_gp"]
            != arms[left]["marked_gain_gp"] - arms[right]["marked_gain_gp"]
        ):
            raise ValueError("Item contributions disagree with the wallet difference")
        return concentration | {
            "cashout_marked_difference_gp": arms[left]["after_unwind_gain_gp"]
            - arms[right]["after_unwind_gain_gp"],
            "collectible_cash_difference_gp": arms[left]["collectible_cash_gp"]
            - arms[right]["collectible_cash_gp"],
        }

    return dict(
        arms=arms,
        item_marked_gain_gp={arm: dict(items) for arm, items in gains.items()},
        learned_minus={
            arm: difference("learned_price", arm) for arm in PRICING.arms if arm != "learned_price"
        },
        flow_minus_original=difference("flow_price", "recent_flow"),
    )


def pooled_pricing(periods, trial=PRICING):
    if any(periods.get(day, {}).get("status") != "graded" for day in trial.dates):
        return None, None
    totals = {arm: Counter() for arm in trial.arms}
    gains = {arm: Counter() for arm in trial.arms}
    for day in trial.dates:
        row = periods[day]
        for arm in trial.arms:
            totals[arm].update(row["arms"][arm])
            # JSON stores item IDs as strings. Convert before the numeric tie break.
            gains[arm].update({int(k): v for k, v in row["item_marked_gain_gp"][arm].items()})
    pooled = pricing_result(totals, gains)
    metrics = ("marked_difference_gp", "cashout_marked_difference_gp")
    versus_all = all(
        row[metric] > 0 for row in pooled["learned_minus"].values() for metric in metrics
    )
    each_pricing_control = all(
        periods[day]["learned_minus"][arm][metric] > 0
        for day in trial.dates
        for arm in ("recent_flow", "flow_price")
        for metric in metrics
    )
    return pooled, versus_all and each_pricing_control


def eligibility(periods):
    if any(periods.get(day, {}).get("status") != "graded" for day in DATES):
        return None
    return {
        arm: all(min(periods[day]["versus_native"][arm].values()) > 0 for day in DATES)
        for arm in ARMS[1:]
    }


def main(trial=BANKING):
    os.umask(0o077)
    root = trial.root
    runtime = root / "runtime"
    archive_paths = [
        Path.home() / "projects/.worktrees/ge-advisor-base362/src",
        Path.home() / "projects/.worktrees/ge-advisor-val4-run5",
        DATA / "dev/research/r66/pypath",
    ]
    sys.path[:0] = list(map(str, [runtime, *archive_paths]))
    os.environ.update(
        PYTHONPATH=os.pathsep.join(map(str, archive_paths)),
        TMPDIR=str(root / "tmp"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    (root / "tmp").mkdir(exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        now = int(datetime.now(UTC).timestamp())
        if now >= start(trial.expires):
            return
        if (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=runtime, text=True).strip()
            != trial.pin
        ):
            raise ValueError("Wrong replay revision")
        if subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"], cwd=runtime
        ):
            raise ValueError("Frozen replay checkout changed")
        from ml.potion_wallet import historical_screen

        historical_screen()
        if trial.price_sha256:
            checked_model(root, trial)
            qualification = root / "historical-qualification.json"
            if (
                digest(qualification) != PRICE_QUALIFICATION
                or not read(qualification)["advance_to_prospective_paper"]
            ):
                raise ValueError("The frozen historical qualification could not be verified")
        captures = archive(root, R65, now, trial)
        periods = {}
        for day in trial.dates:
            period = root / day
            period.mkdir(exist_ok=True)
            result = period / "grade.json"
            seal = period / "grade-receipt.json"
            unresolved = period / "unresolved.json"
            try:
                if unresolved.exists():
                    periods[day] = read(unresolved)
                    continue
                if seal.exists():
                    if read(seal) != dict(
                        grade=digest(result), inputs=digest(period / "inputs.json")
                    ):
                        raise ValueError(f"Saved grade or input manifest changed: {day}")
                    periods[day] = read(result)
                    continue
                manifest, waiting = inputs(root, day, captures, now, trial)
                if waiting:
                    periods[day] = waiting
                    continue
                periods[day] = wallet_run(root, day, manifest, trial)
                save(result, periods[day])
                save(seal, dict(grade=digest(result), inputs=digest(period / "inputs.json")))
            except IncompleteMarket as error:
                periods[day] = dict(status="unresolved frozen market", error=str(error))
                save(unresolved, periods[day])
            except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as error:
                periods[day] = dict(status="grade failed", error=str(error))
        if trial.price_sha256:
            pooled, eligible = pooled_pricing(periods, trial)
            extra = dict(
                pooled=pooled,
                price_model_sha256=trial.price_sha256,
                historical_qualification_sha256=PRICE_QUALIFICATION,
                registered_arms=trial.arms,
            )
        else:
            eligible, extra = eligibility(periods), {}
        save(
            root / "status.json",
            dict(
                as_of_utc=datetime.fromtimestamp(now, UTC).isoformat(),
                commit=trial.pin,
                grader_sha256=digest(Path(__file__)),
                captures=[c["stamp"] for c in captures if not c.get("rotated")],
                rotated_captures=[c["stamp"] for c in captures if c.get("rotated")],
                periods=periods,
                eligible_for_wider_paper_trial=eligible,
                **extra,
            ),
        )
        if eligible is not None:
            (root / "finished").touch()
        if any(s["status"] == "grade failed" for s in periods.values()):
            raise RuntimeError("One or more periods failed. See status.json and per-arm logs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pricing", action="store_true", help="run the December 16/19/22 pricing trial"
    )
    main(PRICING if parser.parse_args().pricing else BANKING)
