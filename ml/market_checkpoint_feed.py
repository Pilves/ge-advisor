"""Read completed market-only checkpoints for the pre-issue paper collectors."""

import hashlib
import json
import re
from datetime import UTC, datetime

NAME = re.compile(r"market-\d{8}T\d{6}Z")
SHA = re.compile("[0-9a-f]{64}")


def completed(root, before):
    """Yield authenticated receipt metadata for published public checkpoints, newest first."""
    for marker in sorted(root.glob("market-*.json"), reverse=True):
        if not NAME.fullmatch(marker.stem) or marker.is_symlink():
            continue
        try:
            original = marker.read_bytes()
        except FileNotFoundError:
            continue
        result = json.loads(original)
        available = result["archived_at"]
        if available >= before:
            continue
        verified_name = datetime.fromtimestamp(available, UTC).strftime("market-%Y%m%dT%H%M%SZ")
        path = marker.with_suffix(".db")
        if (
            result["source_kind"] != "hourly_market_checkpoint"
            or result["market_file"] != path.name
            or marker.stem != verified_name
            or not 0 < result["started_at"] <= available
            or not SHA.fullmatch(result["source_market_sha256"])
            or path.is_symlink()
        ):
            raise ValueError("Invalid market-only checkpoint receipt or path")
        if not path.is_file():
            # Retention removes the sidecar before its DB. An iterator may already
            # have read the sidecar when the pair rotates out.
            if not path.exists():
                continue
            raise ValueError("Checkpoint database is not a regular file")
        # The pinned sealer's existing source.json format also stores its original publication
        # digest. Keep the original checkpoint marker intact and attribute both in the incident.
        result.update(
            release=marker.stem,
            release_started_at=result["started_at"],
            checkpoint_marker_sha256=hashlib.sha256(original).hexdigest(),
        )
        raw = (json.dumps(result, sort_keys=True, allow_nan=False) + "\n").encode()
        yield path, raw, result


def prefer(root, now, issue, stale_seconds, ordinary, status):
    """Use a more recent completed public source with the original bar-age requirement."""
    for path, raw, result in completed(root, min(now, issue)):
        if ordinary and ordinary[2]["release_started_at"] >= result["started_at"]:
            return ordinary, status
        bar = result["newest_closed_nonempty_5m"]
        valid = bar is not None and 300 <= issue - bar <= stale_seconds
        if not valid and status == "eligible":
            return ordinary, status
        return (path, raw, result), "eligible" if valid else "stale_public_market"
    return ordinary, status


def pin(primary, stage, documents, link):
    path, raw, record = primary
    folder = stage / "hourly-checkpoint"
    folder.mkdir()
    named = folder / "full.db"
    link(path, named)
    marker = path.with_suffix(".json").read_bytes()
    if hashlib.sha256(marker).hexdigest() != record["checkpoint_marker_sha256"]:
        raise ValueError("Checkpoint completion marker changed before sealing")
    (folder / "checkpoint.json").write_bytes(marker)
    (folder / "source.json").write_bytes(raw)
    documents[str(named)] = {
        "source": str(path),
        "sha256": record["source_market_sha256"],
        "role": "issue_market",
        "source_kind": "hourly_market_checkpoint",
        "available_after": record["archived_at"],
        "marker_sha256": hashlib.sha256(raw).hexdigest(),
        "checkpoint_marker_sha256": record["checkpoint_marker_sha256"],
    }
    return named
