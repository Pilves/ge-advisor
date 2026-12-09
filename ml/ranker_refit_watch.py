"""Build the pre-Nov11 ranker on verified offline data and grade fixed development controls."""

import argparse
import fcntl
import json
import pickle
import sqlite3
import tempfile
import time
import traceback
from contextlib import closing
from pathlib import Path

from ml import ranker_refit_build as build
from ml import ranker_refit_validation as validation
from ml import warm_start as warm
from ml import wiki_5m_audit as archive
from ml.ranker_refit import load_ranker

CLOSING = (
    Path.home()
    / ".local/share/ge-advisor/ml/native-vintages-20261120/releases/20261119T225836Z-e8czcwol"
)
COLD_SHA = "5718672098f30dc8cba54014ccf37978205c7f1217b3d3e5aac3fe12ee9c56aa"
PRIOR_SHA = "c767e74941a04d764ac3b3d6d87c90701bf98327927100dda6dbee90cf0574ab"
CLOSING_SHA = "50563b9f04de9186a71df9ae6752da9345d19a594c68ff531159c9e1a878df1c"


def progress(directory):
    with closing(archive.readonly(directory / "requests.db")) as db:
        seq, start, end = db.execute(
            "SELECT next_ts,start_ts,end_ts FROM progress WHERE id=1"
        ).fetchone()
        first, last = db.execute("SELECT min(started_ms),max(received_ms) FROM attempts").fetchone()
    if (start, end) != (archive.FIRST, archive.END) or not start <= seq <= end or seq % 300:
        raise build.EvidenceError("Wrong archive registration or cursor")
    done = (seq - start) // 300
    remaining = (end - seq) // 300
    per = (last - first) / (1000 * max(done - 1, 1)) if first and last and done > 1 else 3.2
    return {
        "registered_starts": archive.TOTAL,
        "terminal_starts": done,
        "remaining": remaining,
        "observed_seconds_per_completed_request": round(per, 3),
        "estimated_archive_finish_if_pace_holds_utc": build.utc(
            time.time() + remaining * max(per, 3.2)
        ),
        "independent_verification_required": True,
    }


def frozen_validation(root):
    folder = root / "ranker-refit/artifacts/validation"
    pin = json.loads((folder / "pin.json").read_bytes())
    if pin != {
        "ranker_sha256": build.digest(folder / "ranker.json"),
        "manifest_sha256": build.digest(folder / "manifest.json"),
    }:
        raise build.EvidenceError("Validation artifact differs from its initial pin")
    return pin


def development(root, ranker):
    area = root / "ranker-refit"
    prior_path = root / "feasible-menu-study/rescreen-path-results.json"
    build.checked_file(prior_path, PRIOR_SHA)
    build.checked_file(CLOSING / "full.db", CLOSING_SHA)
    build.checked_file(
        CLOSING / "source.json", "59be2b2ee3ce36e97e2cb3ba84da225874683cd2515fb8d9cb463ef41c9208f3"
    )
    captured = json.loads((CLOSING / "source.json").read_bytes())["archived_at"]
    prior = json.loads(prior_path.read_bytes())
    m, observed = build.learning.all_menus(
        root / "pick-study/native-candidates.csv", root / "pick-study/native-clocks.json"
    )
    work = root / "ml-work"
    sources = {k: work / k for k in m["source_sha256"]}
    for k, p in sources.items():
        build.checked_file(p, m["source_sha256"][k])
    fitted = root / "warm-fit-transfer/cold-frequency.pkl"
    build.checked_file(fitted, COLD_SHA)
    cold, rates, _ = pickle.loads(fitted.read_bytes())
    with tempfile.TemporaryDirectory(dir=area / "tmp") as stage:
        paths, n = warm.funded_paths(
            sources[m["market"]],
            [sources[k] for k in m["catalogues"]],
            {r["ts"]: r for r in m["clocks"]},
            observed,
            prior,
            dict.fromkeys(warm.FITS, ranker),
            cold,
            rates,
            Path(stage),
        )
    terminal = max(r["ts"] for r in prior["clocks"]) + 7200
    build.write_json(area / "development-paths.json", paths)
    return {
        "interpretation": (
            "Fixed comparison on two previously studied development dates using one slot and "
            "2.5M neutral sizing. The program's shared 100M/eight-slot scorer belongs to r49."
        ),
        "utc_dates": ["2026-11-18", "2026-11-19"],
        "quotes_compared": n,
        "common_clocks": 45,
        "control_paths_reproduced": 6,
        "primary_refit_sha256": ranker.manifest["ranker_sha256"],
        "archived_control_paths_sha256": PRIOR_SHA,
        "raw_paths_sha256": build.digest(area / "development-paths.json"),
        "elapsed": warm.calendar_targets(paths, terminal),
        **warm.economics(paths, CLOSING / "full.db", captured, terminal),
    }


def final_note(path, report):
    marker = f"<!-- r35-ranker-refit-validation-{report['status']}-v1 -->"
    with path.open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        file.seek(0)
        if marker in file.read():
            return
        text = f"**{report['status']}**. {report.get('reason', '')}"
        if report.get("artifact"):
            a = report["artifact"]
            text += (
                f" Validation weights SHA256 `{a['ranker_sha256']}`, "
                f"manifest `{a['manifest_sha256']}`."
            )
        if report.get("development"):
            text += " Fixed November 18–19 comparison completed on all 45 development clocks."
        file.write(
            f"\n## Dated warm-ranker validation fit · {report['updated_utc']}\n\n{text} "
            f"[Fit receipt]({report['receipt']})\n\n{marker}\n"
        )


def handoff(root, report):
    final_note(root / "FOR_CLAUDE.md", report)
    final_note(root / "ranker-refit/HANDOFF-ML-RANKER.md", report)


def terminal_audit(report, directory):
    if (
        report.get("archive") != str(directory.resolve())
        or report.get("official_endpoint") != archive.SOURCE
    ):
        return False
    journal = report.get("journal_state")
    if (
        journal is None
        and report.get("terminal_starts") == archive.TOTAL
        and report.get("pending") == 0
    ):
        # A completed audit from the original contract also contains the full registered range.
        journal = {k: report.get(k) for k in ("first", "end_exclusive", "next_ts")}
    return journal == {"first": archive.FIRST, "end_exclusive": archive.END, "next_ts": archive.END}


def watch(root, directory, *, poll=300):
    area = root / "ranker-refit"
    cert = root / "five-minute-audit/coverage.json"
    area.mkdir(parents=True, exist_ok=True)
    (area / "tmp").mkdir(exist_ok=True)
    final = area / "final.json"

    def status(state, **items):
        data = dict(
            status=state,
            updated_utc=build.utc(time.time()),
            **items,
        )
        build.write_json(area / "status.json", data)
        return data

    with (area / "watch.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.is_file():
            handoff(root, json.loads(final.read_bytes()))
            return
        pin = None
        try:
            while True:
                observed = progress(directory)
                if observed["remaining"] == 0 and cert.exists():
                    verification = json.loads(cert.read_bytes())
                    observed["last_audit_status"] = verification.get("status")
                    if (
                        terminal_audit(verification, directory)
                        and verification["status"] == "failed"
                        and verification.get("violations")
                    ):
                        raise build.EvidenceError(
                            f"Archive verification failed: {verification['violations']}"
                        )
                    if terminal_audit(verification, directory) and verification[
                        "status"
                    ].startswith("verified"):
                        validation.verify_dependency(verification, directory)
                        break
                status("waiting_for_verified_archive", **observed)
                time.sleep(poll)
            status("fitting_validation")
            if not (area / "artifacts/validation/manifest.json").exists():
                validation.validation(root, directory, cert)
            pin = frozen_validation(root)
            ranker = load_ranker(
                "validation",
                area / "artifacts",
                allow_reconstructed=True,
                expected_sha256=pin["ranker_sha256"],
            )
            ready = status(
                "validation_fit_ready_development_pending",
                artifact=pin,
                receipt=str(area / "artifacts/validation/manifest.json"),
                reason="The event-time fit is ready for r49 with allow_reconstructed=True.",
            )
            handoff(root, ready)
            comp = development(root, ranker)
            build.write_json(area / "development-comparison.json", comp)
            final_report = status(
                "complete",
                artifact=pin,
                development=str(area / "development-comparison.json"),
                receipt=str(final),
            )
        except build.EvidenceError as error:
            final_report = status(
                "rejected_on_evidence",
                artifact=pin,
                reason=f"{type(error).__name__}: {error}",
                receipt=str(final),
            )
            traceback.print_exc()
        except (OSError, sqlite3.OperationalError) as error:
            status("retrying_io", reason=str(error), artifact=pin)
            raise
        except Exception as error:
            status(
                "retrying_operational_error",
                reason=f"{type(error).__name__}: {error}",
                artifact=pin,
            )
            raise
        build.write_json(final, final_report)
        handoff(root, final_report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=build.ROOT)
    parser.add_argument("--archive", type=Path, default=archive.ROOT)
    args = parser.parse_args()
    watch(args.root, args.archive)
