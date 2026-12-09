"""Grade the registered November 20–26 native picks from completed offline archives.

--archive is the bounded watcher's directory; --baseline-manifest is the original
November 19 native-clocks.json; --source-root resolves the paths recorded in it.
--output is a new directory under ML storage. A repeat verifies the existing
result. The terminal price copy supplies bars only. Each archived compact's items
and trades become eligible strictly after both receipt and its capture. The
output is a historical reconstruction, separate from any pre-issued paper files.
"""

import argparse
import fcntl
import json
import os
import tempfile
import time
from pathlib import Path

from ml import native_vintages as vintages

BASELINE_SHA256 = "903aeed6ce3d4c0a6a4d7966752a69406b4f3ca34281fd22e9c2e6cfe91ae1dc"
ARTIFACTS = (
    "native-candidates.csv",
    "native-clocks.json",
    "choices.json",
    "economics.json",
    "bankroll.json",
)


def read_json(path):
    return json.loads(path.read_bytes())


def check_file(path, expected):
    if vintages.file_hash(path) != expected:
        raise ValueError(f"Input or output digest mismatch for {path}")


def inputs(archive, baseline, source_root):
    coverage = read_json(archive / "coverage.json")
    if coverage.get("terminal_outcome") != {"status": "ready", "source": "outcome/source.json"}:
        raise ValueError("The watcher has no completed terminal outcome")
    marker = archive / "outcome/source.json"
    outcome = read_json(marker)
    market = archive / "outcome/full.db"
    acquired = outcome["outcome_archived_at"]
    if not vintages.STOP <= acquired < vintages.GRACE_END or acquired > time.time():
        raise ValueError("Final outcome capture time is invalid")
    bars = vintages.outcome_coverage(market, acquired)
    if not bars or bars != outcome["accepted_bars"]:
        raise ValueError("Terminal tape lacks its recorded funded closing bars")
    check_file(market, outcome["source_market_sha256"])
    check_file(baseline, BASELINE_SHA256)
    original = read_json(baseline)
    keys = [*original["catalogues"], original["market"]]
    if set(keys) != set(original["source_sha256"]):
        raise ValueError("Original native manifest omits a source digest")
    catalogues, hashes = [], {str(market): outcome["source_market_sha256"]}
    for name in dict.fromkeys(keys):
        path = (source_root / name).resolve(strict=True)
        sha = original["source_sha256"][name]
        check_file(path, sha)
        hashes[str(path)] = sha
        catalogues.append(path)
    records = []
    for directory in sorted((archive / "releases").iterdir()):
        if not vintages.RELEASE.fullmatch(directory.name):
            continue
        record = read_json(directory / "source.json")
        if record["release"] != directory.name or not (
            vintages.START <= record["release_started_at"] <= record["archived_at"] < vintages.STOP
        ):
            raise ValueError(f"Invalid captured catalogue vintage {directory}")
        compact = directory / "market.db"
        check_file(compact, record["catalogue_sha256"])
        hashes[str(compact)] = record["catalogue_sha256"]
        records.append((record["archived_at"], compact))
    if len(records) != coverage["archived_releases"]:
        raise ValueError("Catalogue inventory differs from watcher coverage")
    availability = {p: stamp for stamp, p in sorted(records)}
    catalogues.extend(availability)
    spec = {
        "baseline_manifest_sha256": BASELINE_SHA256,
        "outcome_marker_sha256": vintages.file_hash(marker),
        "source_sha256": hashes,
        "catalogues_in_order": list(map(str, catalogues)),
        "archived_catalogues_available_after": {str(p): t for p, t in availability.items()},
        "outcome_market": str(market),
        "terminal_bars": bars,
        "failed_releases": coverage["failed_releases"],
        "unverified_rotation_gaps": coverage["unverified_rotation_gaps"],
    }
    return market, catalogues, availability, spec


def grade(stage, market, catalogues, availability, baseline, spec):
    # Load the model stack only after authenticating the terminal evidence.
    from threadpoolctl import threadpool_limits

    from ml import native_bankroll, native_candidates, native_pick_replay

    with threadpool_limits(limits=1):
        exported = native_candidates.export(
            native_pick_replay.FIRST_NATIVE,
            vintages.ISSUE_END,
            market,
            catalogues,
            stage,
            top_k=5,
            reference=baseline,
            include_market_catalogue=False,
            catalogue_available_at=availability,
        )
        if (
            exported["source_sha256"] != spec["source_sha256"]
            or exported["native_reference"]["sha256"] != BASELINE_SHA256
        ):
            raise ValueError("A pinned input changed during native menu reconstruction")
        csv, clocks = stage / ARTIFACTS[0], stage / ARTIFACTS[1]
        economics, choices = native_pick_replay.evaluate(market, csv, clocks, forward=True)
        if economics["source_sha256"] != spec["source_sha256"][str(market)]:
            raise ValueError("Final market tape changed during grading")
        vintages.save_json(stage / "choices.json", choices)
        economics["choices_sha256"] = vintages.file_hash(stage / "choices.json")
        vintages.save_json(stage / "economics.json", economics)
        primary = economics["scenarios"]["bid30m-exit2h-touch0.5"]
        if primary["common_clocks"] == 0 and economics["decision"]["status"] == "incomplete":
            bankroll = {
                "status": "incomplete",
                "reason": "no common primary orders",
                "common_clocks": 0,
            }
        else:
            bankroll = native_bankroll.run(market, csv, clocks, stage, forward=True)
        vintages.save_json(stage / "bankroll.json", bankroll)


def run(archive, baseline, source_root, output):
    market, catalogues, availability, spec = inputs(archive.resolve(), baseline, source_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = os.open(output.parent, os.O_DIRECTORY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        if output.exists():
            result = read_json(output / "run.json")
            if result["inputs"] != spec or set(result["artifacts"]) != set(ARTIFACTS):
                raise ValueError(
                    "Existing result has different inputs or an incomplete artifact set"
                )
            for name, sha in result["artifacts"].items():
                check_file(output / name, sha)
            return result
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=".native-forward-") as tmp:
            stage = Path(tmp) / "results"
            stage.mkdir()
            grade(stage, market, catalogues, availability, baseline, spec)
            result = {
                "study": "native_pick_2026-11-20_to_2026-11-26",
                "evidence": "receipt_timed_reconstruction",
                "inputs": spec,
                "artifacts": {name: vintages.file_hash(stage / name) for name in ARTIFACTS},
            }
            vintages.save_json(stage / "run.json", result)
            for name in ARTIFACTS:
                with (stage / name).open("rb") as stream:
                    os.fsync(stream.fileno())
            stage.rename(output)
            os.fsync(directory)
        return result
    finally:
        os.close(directory)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("archive", "baseline-manifest", "source-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.archive, args.baseline_manifest, args.source_root, args.output)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"Native forward run could not complete: {exc}\n")
    print(f"Verified complete native forward results at {args.output}")


if __name__ == "__main__":
    main()
