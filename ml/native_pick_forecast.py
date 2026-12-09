"""Seal one paper-only engine, frequency and native-model decision before its UTC issue hour."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from threadpoolctl import threadpool_limits

from ge_advisor import db
from ge_advisor.config import Config
from ge_advisor.ingest import bucket_stale_after_s
from ml import native_candidates
from ml import native_pick_replay as study
from ml.selloff_trial import digest, seal
from ml.snapshots import open_snapshot


def source_info(path, before, *, primary):
    """Read public fields only. Reduced catalogue vintages need no market-bar history."""
    with open_snapshot(path, market_only=True) as con:
        if primary and con.execute("PRAGMA application_id").fetchone()[0] != db.MARKET_ID:
            raise ValueError("Use the completed split public market copy as the primary input")
        receipts = con.execute(
            "SELECT (SELECT max(fetched_at) FROM fetch_log), (SELECT max(updated_at) FROM items), "
            "max(fetched_at),max(high_time),max(low_time) FROM latest"
        ).fetchone()
        if any(value is not None and value >= before for value in receipts):
            raise ValueError(
                f"Source contains a receipt or trade at or after the read cutoff: {path}"
            )
        if (
            primary
            and con.execute(
                "SELECT 1 FROM fetch_log WHERE endpoint IN ('5m', '1h') AND http_status=200 "
                "AND n_items>0 AND ts+CASE endpoint WHEN '5m' THEN 300 ELSE 3600 END>=? LIMIT 1",
                (before,),
            ).fetchone()
        ):
            raise ValueError("Primary market contains a bar that has not closed by the read cutoff")
        last = con.execute(
            "SELECT max(ts) FROM fetch_log WHERE endpoint='5m' AND http_status=200 "
            "AND n_items>0 AND fetched_at>=ts+300"
        ).fetchone()[0]
    info = {
        "sha256": digest(path),
        "latest_fetch_receipt": receipts[0],
        "latest_item_update": receipts[1],
        "latest_price_receipt": receipts[2],
        "latest_closed_five_minute_bucket": last,
    }
    marker = path.parent / "source.json"
    if marker.is_file():
        meta = json.loads(marker.read_bytes())
        if info["sha256"] not in (meta.get("source_market_sha256"), meta.get("catalogue_sha256")):
            raise ValueError(f"Archived source digest mismatch for {path}")
        if not 0 < meta["release_started_at"] <= meta["archived_at"] < before:
            raise ValueError(f"Archived source time exceeds the read cutoff for {path}")
        info["archive_marker_sha256"] = digest(marker)
    marker = path.parent / "backup.json"
    if marker.is_file():
        meta = json.loads(marker.read_bytes())
        if any(
            meta[key] >= before
            for key in ("release_started_at", "completed_at", "archived_at")
            if key in meta
        ):
            raise ValueError(f"Completed backup time exceeds the read cutoff for {path}")
        if meta["sha256"].get(path.name) != info["sha256"]:
            raise ValueError(f"Completed backup digest mismatch for {path}")
        info["backup_marker_sha256"] = digest(marker)
    return info


def seal_hour(market, catalogues, candidates, clock_file, issue, destination):
    before = int(time.time())
    if type(issue) is not int or issue % study.HOUR or not before < issue < 2**63:
        raise ValueError("Native paper issue must be a future whole UTC hour")
    if destination.exists():
        raise FileExistsError(destination)
    fit = issue // study.DAY * study.DAY
    if before < fit - study.BUCKET_S:
        raise ValueError("The daily training receipt window is still open")
    market, candidates, clock_file = (
        p.resolve(strict=True) for p in (market, candidates, clock_file)
    )
    catalogues = list(dict.fromkeys(p.resolve(strict=True) for p in catalogues))
    sources = list(dict.fromkeys([market, *catalogues]))
    inputs = [*sources, candidates, clock_file]

    # Pin the resolved release paths and detect replacement or modification while reading.
    def signature(path):
        st = path.stat()
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    initial = {p: signature(p) for p in inputs}
    primary = source_info(market, before, primary=True)
    newest = primary["latest_closed_five_minute_bucket"]
    if newest is None or issue - newest > bucket_stale_after_s("5m", Config()):
        raise ValueError("Primary market checkpoint is stale for the requested issue")
    provenance = {str(market): primary}
    for p in sources[1:]:
        provenance[str(p)] = source_info(p, before, primary=False)
    manifest, history = study.load_menus(candidates, clock_file)
    expected_sources = [manifest["market"], *manifest["catalogues"]]
    history_hashes = manifest["source_sha256"]
    if set(expected_sources) != set(history_hashes) or not set(history_hashes.values()) <= {
        row["sha256"] for row in provenance.values()
    }:
        raise ValueError(
            "Supply the exact archived sources named in the candidate history manifest"
        )
    # At a midnight fit the last possibly mature native issue is three hours earlier.
    expected = set(range(study.FIRST_NATIVE, fit - 2 * study.HOUR, study.HOUR))
    if any(
        r.get("catalogue") is not None and r["catalogue"] >= r["ts"] for r in manifest["clocks"]
    ):
        raise ValueError("Candidate history includes a catalogue not yet known at its issue")
    declared = {r["ts"] for r in manifest["clocks"]}
    if not expected <= declared or any(t >= before or t % study.HOUR for t in declared):
        raise ValueError("Candidate history has an incomplete training grid or a future issue")
    training = {t: rows for t, rows in history.items() if t in expected}
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    menu = []

    def collect(row, ranked, params, ctx):
        menu.extend(native_candidates.alternatives(row, ranked, params, ctx, 5))

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="native-issue-") as scratch:
        [clock] = native_candidates.replay(
            [issue], market, catalogues, Path(scratch), on_screen=collect
        )
    if clock["status"] not in ("order", "abstained"):
        raise ValueError(f"Native engine inputs unavailable: {clock['status']}")
    # Tape and outcome reconstruction are confined to earlier training menus.
    tape = study.ExecutionTape(market, training or {fit - 3 * study.HOUR: []})
    menus = dict(training)
    if menu:
        menus[issue] = menu
    with threadpool_limits(limits=1):
        picks, days = study.select_picks(tape, market, menus, [fit])
    selected = picks.get(issue)
    if menu and (not selected or selected["frequency"] is None):
        raise ValueError("No supported within-menu frequency comparator")
    by_id = {row["item_id"]: row for row in menu}
    if any(signature(p) != initial[p] for p in inputs):
        raise ValueError("An input changed while preparing the paper decision")
    record = {
        "model": "engine-native-incremental-gp-v1",
        "kind": "preissued_paper_decision",
        "issue": issue,
        "issued_at": int(time.time()),
        "input_receipts_before": before,
        "fit": fit,
        "native_label_receipts_before": fit - study.BUCKET_S,
        "frequency_label_receipts_before": fit - 4 * study.HOUR,
        "status": clock["status"],
        "native_clock": clock,
        "market": str(market),
        "catalogues": [str(p) for p in catalogues],
        "sources": provenance,
        "candidate_sha256": manifest["candidates_sha256"],
        "history_manifest_sha256": digest(clock_file),
        "training": days[study.utc_date(fit)],
        "menu": menu,
        "selection": selected,
        "orders": {arm: by_id[selected[arm]] if selected else None for arm in study.ARMS},
    }
    seal(destination, record, deadline=issue, clock=time.time)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--market", type=Path, required=True)
    p.add_argument(
        "--catalogue",
        type=Path,
        action="append",
        default=[],
        help="Dated public inputs; include the original candidate-history market here",
    )
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--clocks", type=Path, required=True)
    p.add_argument("--issue", type=int, required=True, help="Future UTC whole-hour Unix seconds")
    p.add_argument("--seal", type=Path, required=True, help="New paper-decision file")
    args = p.parse_args()
    try:
        record = seal_hour(
            args.market, args.catalogue, args.candidates, args.clocks, args.issue, args.seal
        )
    except (FileNotFoundError, FileExistsError, KeyError, TimeoutError, ValueError) as exc:
        p.exit(2, f"Native paper issue refused: {exc}\n")
    print(f"Sealed {record['status']} for {record['issue']} at {args.seal}")


if __name__ == "__main__":
    main()
